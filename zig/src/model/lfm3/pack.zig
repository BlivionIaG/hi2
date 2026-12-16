//! LFM3-Omni-2B checkpoint -> `.hix2pack`.
//!
//! The model is shipped unquantized (BF16). The pack keeps every HF tensor under its original
//! name (the runner indexes by those names, so there is no second key map to maintain) and
//! converts BF16 -> FP16, the gfx1030 compute dtype. F32 tensors (the codec iSTFT window) stay
//! F32. The audio codec lives in `audio_tokenizer/model.safetensors` and is stored in the same
//! pack under the `audio_tokenizer.` prefix.
const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const st = @import("../../loader/safetensors.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const model_pack = @import("../pack.zig");
const hi4_dequant = @import("../../loader/hi4_dequant.zig");

pub const CODEC_PREFIX = "audio_tokenizer.";

/// Largest finite FP16 magnitude. A BF16 weight above this would become +/-inf.
const F16_MAX: f32 = 65504.0;

const ItemKind = enum { tensor, sumq };

const Item = struct {
    dir: *st_dir.SafetensorsDir,
    prefix: []const u8,
    /// Original tensor key for `.tensor`; the weight prefix for `.hi4`.
    key: []const u8,
    name: []const u8,
    kind: ItemKind,
    rows: usize = 0,
    cols: usize = 0,
    group: usize = 0,
    escape_sumq: bool = false,
};

fn itemName(allocator: std.mem.Allocator, prefix: []const u8, key: []const u8) ![]const u8 {
    return std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, key });
}

fn addDirItems(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(Item),
    dir: *st_dir.SafetensorsDir,
    prefix: []const u8,
    mc: anytype,
) !void {
    var keys = std.ArrayList([]const u8).empty;
    try collectKeys(allocator, dir, &keys);
    for (keys.items) |k| {
        if (std.mem.indexOf(u8, k, ".hi4_") != null) {
            try list.append(allocator, .{
                .dir = dir,
                .prefix = prefix,
                .key = k,
                .name = try itemName(allocator, prefix, k),
                .kind = .tensor,
            });
            if (std.mem.endsWith(u8, k, ".hi4_weight")) {
                const base = k[0 .. k.len - ".hi4_weight".len];
                const res = (try dir.getTensor(k)) orelse return error.MissingTensor;
                const shape = res.meta.shapeSlice();
                if (shape.len != 2 or shape[1] % 4 != 0 or shape[1] == 0) return error.InvalidHi4Tensor;
                try list.append(allocator, .{
                    .dir = dir,
                    .prefix = prefix,
                    .key = base,
                    .name = try std.fmt.allocPrint(allocator, "{s}{s}.hi4_sumq", .{ prefix, base }),
                    .kind = .sumq,
                    .rows = shape[0],
                    .cols = shape[1] * 8,
                    .group = mc.hi4_group_size,
                });
            } else if (std.mem.endsWith(u8, k, ".hi4_esc_rows")) {
                const base = k[0 .. k.len - ".hi4_esc_rows".len];
                const er = (try dir.getTensor(k)) orelse return error.MissingTensor;
                const ek = try std.fmt.allocPrint(allocator, "{s}.hi4_esc_weight8", .{base});
                const ew = (try dir.getTensor(ek)) orelse return error.MissingTensor;
                const shape = ew.meta.shapeSlice();
                if (shape.len != 2 or shape[1] % mc.hi4_group_size != 0) return error.InvalidHi4Tensor;
                try list.append(allocator, .{
                    .dir = dir,
                    .prefix = prefix,
                    .key = base,
                    .name = try std.fmt.allocPrint(allocator, "{s}{s}.hi4_esc_sumq", .{ prefix, base }),
                    .kind = .sumq,
                    .rows = er.meta.numel(),
                    .cols = shape[1],
                    .group = mc.hi4_group_size,
                    .escape_sumq = true,
                });
            }
            continue;
        }
        try list.append(allocator, .{
            .dir = dir,
            .prefix = prefix,
            .key = k,
            .name = try itemName(allocator, prefix, k),
            .kind = .tensor,
        });
    }
}

fn nibbleSum(word: u32) i32 {
    var s: i32 = 0;
    inline for (0..8) |j| {
        const q: i32 = @intCast((word >> @as(u5, @intCast(j * 4))) & 0xF);
        s += if (q >= 8) q - 16 else q;
    }
    return s;
}

/// Pack-derived zero-point terms: sum of the int4 codes per group.
fn computeSumq(allocator: std.mem.Allocator, item: Item) ![]u8 {
    const suffix = if (item.escape_sumq) ".hi4_esc_weight8" else ".hi4_weight";
    const key = try std.fmt.allocPrint(allocator, "{s}{s}", .{ item.key, suffix });
    defer allocator.free(key);
    const res = (try item.dir.getTensor(key)) orelse return error.MissingTensor;
    const groups = item.cols / item.group;
    if (item.rows * groups == 0) return error.InvalidHi4Tensor;
    const out = try allocator.alloc(u8, item.rows * groups * 4);
    errdefer allocator.free(out);
    if (item.escape_sumq) {
        for (0..item.rows) |r| {
            for (0..groups) |g| {
                var s: i32 = 0;
                const base = r * item.cols + g * item.group;
                for (0..item.group) |j| s += @as(i8, @bitCast(res.bytes[base + j]));
                std.mem.writeInt(i32, out[(r * groups + g) * 4 ..][0..4], s, .little);
            }
        }
    } else {
        const gw = item.group / 8;
        for (0..item.rows) |r| {
            for (0..groups) |g| {
                var s: i32 = 0;
                const base = r * (item.cols / 8) + g * gw;
                for (0..gw) |j| {
                    const word = std.mem.readInt(u32, res.bytes[(base + j) * 4 ..][0..4], .little);
                    s += nibbleSum(word);
                }
                std.mem.writeInt(i32, out[(r * groups + g) * 4 ..][0..4], s, .little);
            }
        }
    }
    return out;
}

/// Fails if converting this BF16 tensor to FP16 would overflow.
pub fn checkBf16FitsF16(bytes: []const u8) !void {
    var i: usize = 0;
    while (i + 1 < bytes.len) : (i += 2) {
        const f = util.common.bf16BitsToF32(std.mem.readInt(u16, bytes[i..][0..2], .little));
        if (std.math.isFinite(f) and @abs(f) > F16_MAX) return error.Bf16OutOfFp16Range;
    }
}

fn outDtype(d: st.DType) !st.DType {
    return switch (d) {
        .bf16, .f16 => .f16,
        .f32 => .f32,
        .f8_e4m3, .i32, .u32, .i8, .u8, .bool_t => d,
        else => error.UnsupportedDType,
    };
}

fn lessStr(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn collectKeys(allocator: std.mem.Allocator, dir: *st_dir.SafetensorsDir, out: *std.ArrayList([]const u8)) !void {
    var it = dir.key_to_shard.keyIterator();
    while (it.next()) |k| try out.append(allocator, k.*);
    std.mem.sort([]const u8, out.items[out.items.len - dir.key_to_shard.count() ..], {}, lessStr);
}

fn cstr(allocator: std.mem.Allocator, s: []const u8) ![:0]u8 {
    const z = try allocator.allocSentinel(u8, s.len, 0);
    @memcpy(z, s);
    return z;
}

fn fileExists(allocator: std.mem.Allocator, path: []const u8) bool {
    const z = cstr(allocator, path) catch return false;
    defer allocator.free(z);
    return linux.errno(linux.access(z.ptr, 0)) == .SUCCESS;
}

pub fn packLfm3CheckpointAtomic(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const cfgs = try model_pack.loadModelConfigs(arena, model_dir, true);
    const cfg_bytes = cfgs.cfg_json.?;
    const gen_bytes = cfgs.gen_json;
    const mc = cfgs.mc;
    if (mc.arch != .lfm3_omni) return error.UnsupportedModelArchitecture;
    try mc.validateKernelSupport();

    var main_dir = try st_dir.SafetensorsDir.open(arena, model_dir);
    defer main_dir.deinit();
    const codec_dir_path = try std.fmt.allocPrint(arena, "{s}/audio_tokenizer", .{model_dir});
    const codec_file = try std.fmt.allocPrint(arena, "{s}/model.safetensors", .{codec_dir_path});
    var codec_dir: ?st_dir.SafetensorsDir = null;
    if (fileExists(arena, codec_file)) codec_dir = try st_dir.SafetensorsDir.open(arena, codec_dir_path);
    defer if (codec_dir) |*d| d.deinit();

    // Deterministic order: main items by name, then codec items by name.
    var items = std.ArrayList(Item).empty;
    try addDirItems(arena, &items, &main_dir, "", mc);
    if (codec_dir) |*cd| try addDirItems(arena, &items, cd, CODEC_PREFIX, mc);

    // Plan + source id (config, then every tensor name/dtype/shape).
    var id_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    id_hasher.update("lfm3v1:");
    id_hasher.update(cfg_bytes);

    var plan = std.ArrayList(hix2pack.PackPlanItem).empty;
    for (items.items) |item| {
        var dt: st.DType = undefined;
        var shape: []const usize = undefined;
        var byte_len: usize = undefined;
        switch (item.kind) {
            .tensor => {
                const res = (try item.dir.getTensor(item.key)) orelse return error.MissingTensor;
                dt = try outDtype(res.meta.dtype);
                shape = try arena.dupe(usize, res.meta.shapeSlice());
                byte_len = res.meta.numel() * dt.byteSize();
            },
            .sumq => {
                if (item.group == 0 or item.cols % item.group != 0) return error.InvalidHi4Tensor;
                dt = .i32;
                shape = try arena.dupe(usize, &.{ item.rows, item.cols / item.group });
                byte_len = item.rows * (item.cols / item.group) * 4;
            },
        }
        try plan.append(arena, .{ .name = item.name, .dtype = dt, .shape = shape, .byte_len = byte_len });
        id_hasher.update(item.name);
        id_hasher.update(&.{@as(u8, @backingInt(dt))});
        for (shape) |d| id_hasher.update(std.mem.asBytes(&@as(u64, d)));
    }
    var src_id: [32]u8 = undefined;
    id_hasher.final(&src_id);

    try plan.append(arena, .{ .name = "meta.config_json", .dtype = .u8, .shape = &.{cfg_bytes.len}, .byte_len = cfg_bytes.len });
    if (gen_bytes) |g| try plan.append(arena, .{ .name = "meta.generation_config_json", .dtype = .u8, .shape = &.{g.len}, .byte_len = g.len });
    try plan.append(arena, .{ .name = "meta.source_id", .dtype = .u8, .shape = &.{src_id.len}, .byte_len = src_id.len });

    const meta = hix2pack.ModelMeta{
        .hidden_size = mc.hidden_size,
        .num_layers = mc.num_hidden_layers,
        .vocab_size = mc.vocab_size,
        .n_experts = 0,
        .intermediate_size = mc.intermediate_size,
        .flags = hix2pack.PACK_FLAG_ARCH_LFM3,
    };

    const tmp_z = try model_pack.allocTmpPathZ(arena, out_pack_path);

    var sw = try hix2pack.PackStreamWriter.beginExclusive(arena, tmp_z, meta, plan.items);
    var finished = false;
    errdefer if (!finished) {
        _ = linux.unlink(tmp_z.ptr);
    };
    defer sw.deinit();

    try out.print("[pack-lfm3] {d} weights -> {s}\n", .{ items.items.len, out_pack_path });
    try out.flush();

    for (items.items) |item| {
        switch (item.kind) {
            .tensor => {
                const res = (try item.dir.getTensor(item.key)) orelse return error.MissingTensor;
                if (res.meta.dtype == .bf16) try checkBf16FitsF16(res.bytes);
                const want = try outDtype(res.meta.dtype);
                const buf = try st_dir.tensorBytesConverted(allocator, res, want);
                defer allocator.free(buf);
                try sw.writeNextEntry(item.name, buf);
            },
            .sumq => {
                const buf = try computeSumq(allocator, item);
                defer allocator.free(buf);
                try sw.writeNextEntry(item.name, buf);
            },
        }
    }
    try sw.writeNextEntry("meta.config_json", cfg_bytes);
    if (gen_bytes) |g| try sw.writeNextEntry("meta.generation_config_json", g);
    try sw.writeNextEntry("meta.source_id", &src_id);

    const hdr = try sw.finish();
    finished = true;
    try model_pack.renameTmpOver(arena, tmp_z, out_pack_path);
    try out.print("[PASS] pack_lfm3_checkpoint ({s}): entries={d} payload={d:.2} GiB\n", .{
        out_pack_path,
        hdr.num_entries,
        @as(f64, @floatFromInt(hdr.payload_bytes)) / (1024.0 * 1024.0 * 1024.0),
    });
    try out.flush();
    return hdr;
}
