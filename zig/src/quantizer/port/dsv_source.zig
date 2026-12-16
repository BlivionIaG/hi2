// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Streaming source reader for DeepSeek-V4.1-Flash and Inkling-style checkpoints.
//!
//! Layouts understood by this reader:
//! - DeepSeek-V4.1-Flash (`deepseek_v41`): per-expert MXFP4 packed `I8` weights with
//!   E8M0 block scales (`layers.N.ffn.experts.M.w1/w2/w3.weight` + `.scale`), MXFP8
//!   dense attention/MLA, shared-expert and indexer/compressor weights (E4M3 + E8M0
//!   scales, either 1x32 rows or 32x32 blocks), and BF16 router/norm/embedding tensors.
//!   Also accepts fused per-expert `gate_up_proj`/`down_proj` and `w13` spellings.
//! - Inkling-style serving checkpoints (`inkling`): stacked routed experts
//!   `...mlp.experts.w13_weight` / `w2_weight` with either NVFP4 packed `U8` weights,
//!   E4M3 block-16 scales, per-expert amax and outer-scale denominator, or MXFP8
//!   E4M3 weights with E8M0 block-32 scales. `w13` rows are interleaved
//!   `[gate0, up0, gate1, up1, ...]`; logical `w1`/`w3` views de-interleave them.
//!
//! The reader is metadata-first and lazy. Opening parses `model.safetensors.index.json`
//! (or the header of `model.safetensors`) and every shard header; it never reads tensor
//! payload bytes until a matrix is decoded. Decoding one binding/expert allocates only
//! that dense f32 `[N, K]` matrix plus bounded temporary packed/scale buffers.
//!
//! Pairing failures are explicit at open time:
//! `error.MissingScalePair`, `error.DuplicateScalePair`, `error.DuplicateTensor`,
//! `error.ScaleShapeMismatch`, `error.InvalidScalePair`.

const std = @import("std");

pub const MAX_RANK = 8;
pub const MXFP4_BLOCK: usize = 32;
pub const MXFP8_BLOCK: usize = 32;
pub const NVFP4_BLOCK: usize = 16;
pub const MAX_HEADER_BYTES: usize = 512 * 1024 * 1024;
pub const MAX_INDEX_BYTES: usize = 256 * 1024 * 1024;

const FP4_VALUES = [16]f32{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

pub const DType = enum {
    f16,
    bf16,
    f32,
    f64,
    i8,
    u8,
    i16,
    u16,
    i32,
    u32,
    i64,
    u64,
    bool_t,
    f8_e4m3,
    f8_e5m2,
    f8_e8m0,

    pub fn fromStr(s: []const u8) !DType {
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F64")) return .f64;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "I16")) return .i16;
        if (std.mem.eql(u8, s, "U16")) return .u16;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "U32")) return .u32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "U64")) return .u64;
        if (std.mem.eql(u8, s, "BOOL")) return .bool_t;
        if (std.mem.eql(u8, s, "F8_E4M3") or
            std.mem.eql(u8, s, "F8_E4M3FN") or
            std.mem.eql(u8, s, "F8_E4M3FNUZ")) return .f8_e4m3;
        if (std.mem.eql(u8, s, "F8_E5M2")) return .f8_e5m2;
        if (std.mem.eql(u8, s, "F8_E8M0") or
            std.mem.eql(u8, s, "F8_E8M0FNU") or
            std.mem.eql(u8, s, "UE8M0")) return .f8_e8m0;
        return error.UnsupportedDType;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .i8, .u8, .bool_t, .f8_e4m3, .f8_e5m2, .f8_e8m0 => 1,
            .f16, .bf16, .i16, .u16 => 2,
            .f32, .i32, .u32 => 4,
            .f64, .i64, .u64 => 8,
        };
    }

    pub fn isFloating(self: DType) bool {
        return switch (self) {
            .f16, .bf16, .f32, .f64 => true,
            else => false,
        };
    }
};

pub const TensorRole = enum {
    routed_expert,
    shared_expert,
    attention,
    router,
    embedding,
    head,
    norm,
    engram,
    vision,
    aligner,
    mtp,
    other,
};

pub const TensorPart = enum {
    weight,
    scale,
    amax,
    denominator,
    global_scale,
    bias,
    other,
};

pub const Projection = enum {
    w1,
    w2,
    w3,
    w13,
    gate_up_proj,
    other,
};

pub const QuantFormat = enum {
    bf16,
    f16,
    f32,
    mxfp4,
    mxfp8,
    nvfp4,
};

pub const ModelFamily = enum {
    deepseek_v41,
    inkling,
    mixed,
    unknown,
};

pub const TensorMeta = struct {
    dtype: DType = .u8,
    shape: [MAX_RANK]usize = @splat(0),
    ndim: u8 = 0,
    /// Byte offset within the shard payload (after the 8-byte header length and header).
    data_offset: usize = 0,
    data_len: usize = 0,
    shard: u32 = 0,

    pub fn dims(self: *const TensorMeta) []const usize {
        return self.shape[0..self.ndim];
    }

    pub fn rank(self: *const TensorMeta) usize {
        return self.ndim;
    }

    pub fn numel(self: *const TensorMeta) usize {
        var n: usize = 1;
        for (self.shape[0..self.ndim]) |d| {
            n = std.math.mul(usize, n, d) catch return 0;
        }
        return n;
    }
};

pub const TensorClassification = struct {
    role: TensorRole = .other,
    part: TensorPart = .other,
    projection: Projection = .other,
    layer: ?usize = null,
    expert: ?usize = null,
};

pub const ReadStats = struct {
    index_bytes_read: usize = 0,
    header_bytes_read: usize = 0,
    payload_bytes_read: usize = 0,
    shard_headers_parsed: usize = 0,
    payload_reads: usize = 0,
};

pub const DenseMatrix = struct {
    allocator: std.mem.Allocator,
    data: []f32,
    rows: usize,
    cols: usize,

    pub fn deinit(self: *DenseMatrix) void {
        self.allocator.free(self.data);
        self.* = undefined;
    }
};

pub const MatrixBinding = struct {
    /// Weight tensor name as stored in the checkpoint.
    weight_name: []const u8,
    /// Paired block-scale tensor (`.scale`, `.weight_scale`, `_weight_scale`, ...).
    scale_name: ?[]const u8 = null,
    /// NVFP4 per-expert (or scalar) amax tensor.
    amax_name: ?[]const u8 = null,
    /// NVFP4 outer-scale denominator tensor (Inkling convention).
    denominator_name: ?[]const u8 = null,
    /// Direct NVFP4 global multiplier (`weight_scale_2`) when amax/denominator are absent.
    global_scale_name: ?[]const u8 = null,
    format: QuantFormat,
    role: TensorRole,
    projection: Projection,
    layer: ?usize = null,
    /// Expert index for DeepSeek-style per-expert tensors; null for stacked/dense.
    expert: ?usize = null,
    /// True when the leading tensor dimension is the expert axis (Inkling `[E, N, K/2]`).
    stacked: bool = false,
    num_experts: usize = 1,
    /// Logical rows of one matrix (for `w13`/`gate_up_proj`, 2 * intermediate).
    rows: usize,
    cols: usize,
    scale_row_block: usize = 1,
    scale_col_block: usize = 32,
    scale_rows: usize = 0,
    scale_cols: usize = 0,
    /// Inkling `w13`: rows are interleaved `[gate0, up0, gate1, up1, ...]`.
    interleaved_w13: bool = false,

    pub fn expertCount(self: *const MatrixBinding) usize {
        return if (self.stacked) self.num_experts else 1;
    }
};

pub const ExpertEntry = struct {
    expert: usize,
    w1_binding: ?u32 = null,
    w2_binding: ?u32 = null,
    w3_binding: ?u32 = null,
    /// Fused gate+up binding (`w13` or `gate_up_proj`).
    fused_binding: ?u32 = null,
};

pub const LayerInfo = struct {
    layer: usize,
    experts: []const ExpertEntry,

    pub fn expertCount(self: *const LayerInfo) usize {
        return self.experts.len;
    }
};

const Entry = struct {
    name: []const u8,
    meta: TensorMeta = .{},
    cls: TensorClassification = .{},
    binding: ?u32 = null,
    have_meta: bool = false,
    shard: u32 = 0,
};

const Shard = struct {
    name: []const u8,
    path: []const u8,
    size: usize = 0,
    payload_start: usize = 0,
};

pub const Source = struct {
    child_allocator: std.mem.Allocator,
    io: std.Io,
    arena: std.heap.ArenaAllocator,
    dir_path: []const u8,
    model_family: ModelFamily,
    shards: []const Shard,
    entries: []Entry,
    names: []const []const u8,
    name_map: std.StringHashMapUnmanaged(usize),
    bindings: []MatrixBinding,
    dense_indices: []const u32,
    layers: []LayerInfo,
    stats: *ReadStats,

    pub fn open(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !Source {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();

        const stats = try a.create(ReadStats);
        stats.* = .{};

        const dir_dup = try a.dupe(u8, dir_path);
        var shard_list: std.ArrayList(Shard) = .empty;
        var entry_list: std.ArrayList(Entry) = .empty;
        var name_map: std.StringHashMapUnmanaged(usize) = .empty;

        const index_path = try std.fs.path.join(a, &.{ dir_dup, "model.safetensors.index.json" });
        const single_path = try std.fs.path.join(a, &.{ dir_dup, "model.safetensors" });
        const has_index = blk: {
            var f = openFileAny(io, index_path, .{}) catch |err| switch (err) {
                error.FileNotFound => break :blk false,
                else => return err,
            };
            f.close(io);
            break :blk true;
        };

        if (has_index) {
            try loadIndex(a, allocator, io, dir_dup, index_path, stats, &shard_list, &entry_list, &name_map);
            // Read every shard header (metadata only) and fill entry metadata.
            for (shard_list.items, 0..) |*shard, shard_idx| {
                var hdr = try openShardHeader(allocator, io, shard.path);
                defer hdr.deinit();
                stats.header_bytes_read += 8 + hdr.header_len;
                stats.shard_headers_parsed += 1;
                shard.size = hdr.file_size;
                shard.payload_start = hdr.payload_start;
                const root = switch (hdr.parsed.value) {
                    .object => |o| o,
                    else => return error.InvalidSafetensors,
                };
                const payload_len = shard.size - shard.payload_start;
                var it = root.iterator();
                while (it.next()) |hdr_entry| {
                    const name = hdr_entry.key_ptr.*;
                    if (std.mem.eql(u8, name, "__metadata__")) continue;
                    const obj = switch (hdr_entry.value_ptr.*) {
                        .object => |o| o,
                        else => return error.InvalidSafetensors,
                    };
                    var meta = try parseTensorMeta(obj, payload_len, a);
                    const entry_idx = name_map.get(name) orelse return error.IndexShardMismatch;
                    var ex = &entry_list.items[entry_idx];
                    if (ex.have_meta) return error.DuplicateTensor;
                    if (ex.shard != shard_idx) return error.IndexShardMismatch;
                    meta.shard = @intCast(shard_idx);
                    ex.meta = meta;
                    ex.have_meta = true;
                }
            }
            for (entry_list.items) |entry| {
                if (!entry.have_meta) return error.MissingTensorInShard;
            }
        } else {
            var hdr = try openShardHeader(allocator, io, single_path);
            defer hdr.deinit();
            stats.header_bytes_read += 8 + hdr.header_len;
            stats.shard_headers_parsed += 1;
            const shard_name = try a.dupe(u8, "model.safetensors");
            const shard_path = try a.dupe(u8, single_path);
            try shard_list.append(a, .{
                .name = shard_name,
                .path = shard_path,
                .size = hdr.file_size,
                .payload_start = hdr.payload_start,
            });
            const payload_len = hdr.file_size - hdr.payload_start;
            const root = switch (hdr.parsed.value) {
                .object => |o| o,
                else => return error.InvalidSafetensors,
            };
            var it = root.iterator();
            while (it.next()) |hdr_entry| {
                const name = hdr_entry.key_ptr.*;
                if (std.mem.eql(u8, name, "__metadata__")) continue;
                const obj = switch (hdr_entry.value_ptr.*) {
                    .object => |o| o,
                    else => return error.InvalidSafetensors,
                };
                var meta = try parseTensorMeta(obj, payload_len, a);
                meta.shard = 0;
                const name_dup = try a.dupe(u8, name);
                const idx = entry_list.items.len;
                if (name_map.contains(name_dup)) return error.DuplicateTensor;
                try entry_list.append(a, .{
                    .name = name_dup,
                    .meta = meta,
                    .have_meta = true,
                    .shard = 0,
                });
                try name_map.put(a, name_dup, idx);
            }
            if (entry_list.items.len == 0) return error.InvalidSafetensors;
        }

        const entries = try entry_list.toOwnedSlice(a);
        const shards = try shard_list.toOwnedSlice(a);

        // Classify every tensor name once (metadata/string only).
        var saw_dsv: bool = false;
        var saw_inkling: bool = false;
        for (entries) |*entry| {
            entry.cls = classifyName(entry.name);
            if (isDeepseekName(entry.name)) saw_dsv = true;
            if (isInklingName(entry.name)) saw_inkling = true;
        }
        const model_family: ModelFamily = if (saw_dsv and saw_inkling)
            .mixed
        else if (saw_dsv)
            .deepseek_v41
        else if (saw_inkling)
            .inkling
        else
            .unknown;

        var grid = LayerGrid{ .a = a };
        for (entries) |entry| {
            if (entry.cls.layer) |layer| try grid.ensure(layer);
        }

        var binding_list: std.ArrayList(MatrixBinding) = .empty;
        var dense_list: std.ArrayList(u32) = .empty;
        for (entries, 0..) |*entry, entry_idx| {
            if (entry.cls.part != .weight) continue;
            const maybe_binding = try buildBindingForWeight(entries, &name_map, entry_idx);
            if (maybe_binding) |binding_val| {
                const b_idx: u32 = @intCast(binding_list.items.len);
                try binding_list.append(a, binding_val);
                entry.binding = b_idx;
                const binding = &binding_list.items[b_idx];
                if (binding.role == .routed_expert) {
                    try grid.addExpertBinding(b_idx, binding);
                } else if (isDenseMatrixRole(binding.role) and !binding.stacked) {
                    try dense_list.append(a, b_idx);
                }
            }
        }

        const bindings = try binding_list.toOwnedSlice(a);
        const dense_indices = try dense_list.toOwnedSlice(a);

        // Sort layers by layer id and experts by expert id.
        std.mem.sort(LayerBuild, grid.list.items, {}, struct {
            fn less(_: void, lhs: LayerBuild, rhs: LayerBuild) bool {
                return lhs.layer < rhs.layer;
            }
        }.less);
        const layers = try a.alloc(LayerInfo, grid.list.items.len);
        for (grid.list.items, 0..) |*lb, li| {
            const exp_slice = try a.alloc(ExpertEntry, lb.experts.count());
            var it = lb.experts.iterator();
            var k: usize = 0;
            while (it.next()) |item| : (k += 1) {
                exp_slice[k] = item.value_ptr.*;
            }
            std.mem.sort(ExpertEntry, exp_slice, {}, struct {
                fn less(_: void, lhs: ExpertEntry, rhs: ExpertEntry) bool {
                    return lhs.expert < rhs.expert;
                }
            }.less);
            layers[li] = .{ .layer = lb.layer, .experts = exp_slice };
        }

        const names = try a.alloc([]const u8, entries.len);
        for (entries, 0..) |entry, i| names[i] = entry.name;

        return .{
            .child_allocator = allocator,
            .io = io,
            .arena = arena,
            .dir_path = dir_dup,
            .model_family = model_family,
            .shards = shards,
            .entries = entries,
            .names = names,
            .name_map = name_map,
            .bindings = bindings,
            .dense_indices = dense_indices,
            .layers = layers,
            .stats = stats,
        };
    }

    pub fn deinit(self: *Source) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn family(self: *const Source) ModelFamily {
        return self.model_family;
    }

    pub fn readStats(self: *const Source) ReadStats {
        return self.stats.*;
    }

    pub fn tensorCount(self: *const Source) usize {
        return self.entries.len;
    }

    pub fn tensorNames(self: *const Source) []const []const u8 {
        return self.names;
    }

    pub fn tensorMeta(self: *const Source, name: []const u8) ?*const TensorMeta {
        const idx = self.name_map.get(name) orelse return null;
        return &self.entries[idx].meta;
    }

    pub fn tensorInfo(self: *const Source, name: []const u8) ?TensorClassification {
        const idx = self.name_map.get(name) orelse return null;
        return self.entries[idx].cls;
    }

    pub fn bindingCount(self: *const Source) usize {
        return self.bindings.len;
    }

    pub fn bindingAt(self: *const Source, idx: usize) *const MatrixBinding {
        return &self.bindings[idx];
    }

    pub fn bindingForWeight(self: *const Source, weight_name: []const u8) ?*const MatrixBinding {
        const entry_idx = self.name_map.get(weight_name) orelse return null;
        const b_idx = self.entries[entry_idx].binding orelse return null;
        return &self.bindings[b_idx];
    }

    pub fn denseCount(self: *const Source) usize {
        return self.dense_indices.len;
    }

    pub fn denseBinding(self: *const Source, idx: usize) *const MatrixBinding {
        const b_idx = self.dense_indices[idx];
        return &self.bindings[b_idx];
    }

    pub fn layerCount(self: *const Source) usize {
        return self.layers.len;
    }

    pub fn layerIdAt(self: *const Source, idx: usize) usize {
        return self.layers[idx].layer;
    }

    pub fn layerAt(self: *const Source, idx: usize) *const LayerInfo {
        return &self.layers[idx];
    }

    pub fn layerInfoAt(self: *const Source, idx: usize) *const LayerInfo {
        return &self.layers[idx];
    }

    pub fn layerInfo(self: *const Source, layer_id: usize) ?*const LayerInfo {
        var lo: usize = 0;
        var hi: usize = self.layers.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.layers[mid].layer == layer_id) return &self.layers[mid];
            if (self.layers[mid].layer < layer_id) lo = mid + 1 else hi = mid;
        }
        return null;
    }

    pub fn expertCount(self: *const Source, layer_id: usize) !usize {
        const info = self.layerInfo(layer_id) orelse return error.UnknownLayer;
        return info.experts.len;
    }

    pub fn expert(self: *const Source, layer_id: usize, expert_id: usize) !ExpertView {
        const info = self.layerInfo(layer_id) orelse return error.UnknownLayer;
        var lo: usize = 0;
        var hi: usize = info.experts.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const ee = info.experts[mid];
            if (ee.expert == expert_id) {
                return .{
                    .source = self,
                    .layer = layer_id,
                    .expert = expert_id,
                    .entry = ee,
                };
            }
            if (ee.expert < expert_id) lo = mid + 1 else hi = mid;
        }
        return error.UnknownExpert;
    }

    pub fn iterateExperts(self: *const Source, layer_id: usize) !ExpertIterator {
        const info = self.layerInfo(layer_id) orelse return error.UnknownLayer;
        return .{
            .source = self,
            .layer = layer_id,
            .entries = info.experts,
        };
    }

    /// Decode a single non-stacked matrix binding to row-major f32 `[rows, cols]`.
    /// For per-expert DeepSeek bindings this decodes that expert's stored matrix.
    pub fn decodeBinding(self: *const Source, binding: *const MatrixBinding, allocator: std.mem.Allocator) !DenseMatrix {
        if (binding.stacked) return error.StackedBindingRequiresExpert;
        return self.decodeBindingRows(binding, null, .all_rows, allocator);
    }

    /// Decode one expert of a stacked binding, or the whole per-expert binding.
    /// Returns the stored projection layout (`w13` remains interleaved).
    pub fn decodeExpertMatrix(self: *const Source, binding: *const MatrixBinding, expert_id: usize, allocator: std.mem.Allocator) !DenseMatrix {
        if (binding.role != .routed_expert) return error.NotExpertBinding;
        const ctx: ?usize = if (binding.stacked) expert_id else null;
        if (!binding.stacked) {
            const be = binding.expert orelse return error.NotExpertBinding;
            if (be != expert_id) return error.ExpertBindingMismatch;
        } else if (expert_id >= binding.num_experts) {
            return error.InvalidExpert;
        }
        return self.decodeBindingRows(binding, ctx, .all_rows, allocator);
    }

    /// Read the complete raw payload slice of a named tensor on demand.
    pub fn readTensorBytes(self: *const Source, allocator: std.mem.Allocator, name: []const u8) ![]u8 {
        const entry_idx = self.name_map.get(name) orelse return error.TensorNotFound;
        const entry = &self.entries[entry_idx];
        const buf = try allocator.alloc(u8, entry.meta.data_len);
        errdefer allocator.free(buf);
        try self.readEntrySlice(entry, 0, buf);
        return buf;
    }

    fn readEntrySlice(self: *const Source, entry: *const Entry, rel_offset: usize, buf: []u8) !void {
        if (rel_offset > entry.meta.data_len or buf.len > entry.meta.data_len - rel_offset) {
            return error.InvalidTensorSlice;
        }
        if (buf.len == 0) return;
        const shard = self.shards[entry.meta.shard];
        var file = try openFileAny(self.io, shard.path, .{});
        defer file.close(self.io);
        const abs: u64 = @intCast(shard.payload_start + entry.meta.data_offset + rel_offset);
        const n = try file.readPositionalAll(self.io, buf, abs);
        if (n != buf.len) return error.TruncatedSafetensors;
        self.stats.payload_reads += 1;
        self.stats.payload_bytes_read += n;
    }

    fn entryByName(self: *const Source, name: []const u8) ?*const Entry {
        const idx = self.name_map.get(name) orelse return null;
        return &self.entries[idx];
    }

    fn readScalarF64(self: *const Source, entry: *const Entry, elem_index: usize) !f64 {
        if (!entry.meta.dtype.isFloating()) return error.InvalidScalePair;
        if (elem_index >= entry.meta.numel()) return error.InvalidScalePair;
        const elem_size = entry.meta.dtype.byteSize();
        var buf: [8]u8 = undefined;
        try self.readEntrySlice(entry, elem_index * elem_size, buf[0..elem_size]);
        return switch (entry.meta.dtype) {
            .f32 => @as(f64, @as(f32, @bitCast(std.mem.readInt(u32, buf[0..4], .little)))),
            .f64 => @as(f64, @bitCast(std.mem.readInt(u64, buf[0..8], .little))),
            .f16 => @as(f64, @as(f32, @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, buf[0..2], .little)))))),
            .bf16 => @as(f64, bf16BitsToF32(std.mem.readInt(u16, buf[0..2], .little))),
            else => unreachable,
        };
    }

    fn decodeBindingRows(
        self: *const Source,
        binding: *const MatrixBinding,
        expert_ctx: ?usize,
        selection: RowSelection,
        allocator: std.mem.Allocator,
    ) !DenseMatrix {
        const weight_entry = self.entryByName(binding.weight_name) orelse return error.TensorNotFound;
        const weight_meta = &weight_entry.meta;
        if (weight_meta.ndim != 2 and weight_meta.ndim != 3) return error.InvalidWeightShape;
        if (binding.rows == 0 or binding.cols == 0) return error.InvalidWeightShape;

        // Validate/resolve expert slice.
        var expert_index: usize = 0;
        var expert_count: usize = 1;
        if (binding.stacked) {
            expert_count = binding.num_experts;
            if (expert_ctx) |e| {
                if (e >= expert_count) return error.InvalidExpert;
                expert_index = e;
            } else {
                return error.StackedBindingRequiresExpert;
            }
            if (weight_meta.ndim != 3 or weight_meta.shape[0] != expert_count) return error.InvalidWeightShape;
        } else {
            if (expert_ctx) |e| {
                if (binding.expert) |be| {
                    if (be != e) return error.ExpertBindingMismatch;
                } else {
                    return error.NotExpertBinding;
                }
            }
            if (weight_meta.ndim != 2) return error.InvalidWeightShape;
        }

        const out_rows = switch (selection) {
            .all_rows => binding.rows,
            .first_half, .second_half, .even_rows, .odd_rows => blk: {
                if (binding.rows % 2 != 0) return error.InvalidFusedProjectionShape;
                break :blk binding.rows / 2;
            },
        };
        const total_elems = std.math.mul(usize, out_rows, binding.cols) catch return error.InvalidWeightShape;
        const out_data = try allocator.alloc(f32, total_elems);
        var out = DenseMatrix{
            .allocator = allocator,
            .data = out_data,
            .rows = out_rows,
            .cols = binding.cols,
        };
        errdefer out.deinit();

        // Weight slice bounds for this expert.
        const expert_weight_len = if (binding.stacked) blk: {
            if (weight_meta.data_len % expert_count != 0) return error.InvalidTensorSize;
            break :blk weight_meta.data_len / expert_count;
        } else weight_meta.data_len;
        const weight_rel = if (binding.stacked) expert_index * expert_weight_len else 0;
        const weight_buf = try allocator.alloc(u8, expert_weight_len);
        defer allocator.free(weight_buf);
        try self.readEntrySlice(weight_entry, weight_rel, weight_buf);

        var scale_buf: ?[]u8 = null;
        defer if (scale_buf) |sb| allocator.free(sb);
        if (binding.scale_name) |scale_name| {
            const scale_entry = self.entryByName(scale_name) orelse return error.TensorNotFound;
            const scale_meta = &scale_entry.meta;
            const expert_scale_len = if (binding.stacked) blk: {
                if (scale_meta.data_len % expert_count != 0) return error.ScaleShapeMismatch;
                break :blk scale_meta.data_len / expert_count;
            } else scale_meta.data_len;
            const expected_scale_bytes = std.math.mul(usize, binding.scale_rows, binding.scale_cols * scale_meta.dtype.byteSize()) catch return error.ScaleShapeMismatch;
            if (expert_scale_len != expected_scale_bytes) return error.ScaleShapeMismatch;
            const scale_rel = if (binding.stacked) expert_index * expert_scale_len else 0;
            scale_buf = try allocator.alloc(u8, expert_scale_len);
            try self.readEntrySlice(scale_entry, scale_rel, scale_buf.?);
        }

        switch (binding.format) {
            .mxfp4 => try decodeMxfp4(binding, selection, weight_buf, scale_buf orelse return error.MissingScalePair, out.data),
            .mxfp8 => try decodeMxfp8(binding, selection, weight_buf, scale_buf orelse return error.MissingScalePair, out.data),
            .nvfp4 => {
                if (scale_buf == null) return error.MissingScalePair;
                var global: f32 = 1.0;
                if (binding.amax_name) |amax_name| {
                    const amax_entry = self.entryByName(amax_name) orelse return error.TensorNotFound;
                    const denom_name = binding.denominator_name orelse return error.MissingScalePair;
                    const denom_entry = self.entryByName(denom_name) orelse return error.TensorNotFound;
                    const amax_idx = if (amax_entry.meta.numel() == expert_count) expert_index else 0;
                    const amax = try self.readScalarF64(amax_entry, amax_idx);
                    const denom = try self.readScalarF64(denom_entry, 0);
                    global = @floatCast(amax / denom);
                } else if (binding.global_scale_name) |gname| {
                    const g_entry = self.entryByName(gname) orelse return error.TensorNotFound;
                    const g_idx = if (g_entry.meta.numel() == expert_count) expert_index else 0;
                    global = @floatCast(try self.readScalarF64(g_entry, g_idx));
                } else {
                    return error.MissingScalePair;
                }
                try decodeNvfp4(binding, selection, weight_buf, scale_buf.?, global, out.data);
            },
            .bf16 => try decodeDenseBits(binding, selection, weight_buf, out.data, .bf16),
            .f16 => try decodeDenseBits(binding, selection, weight_buf, out.data, .f16),
            .f32 => try decodeDenseBits(binding, selection, weight_buf, out.data, .f32),
        }
        return out;
    }
};

pub const ExpertView = struct {
    source: *const Source,
    layer: usize,
    expert: usize,
    entry: ExpertEntry,

    /// Binding index for a logical projection (null when that projection is absent).
    /// `.w1`/`.w3` may resolve to the same fused `w13`/`gate_up_proj` binding.
    pub fn bindingIndex(self: ExpertView, proj: Projection) ?usize {
        const b: ?u32 = switch (proj) {
            .w1 => self.entry.w1_binding orelse self.entry.fused_binding,
            .w2 => self.entry.w2_binding,
            .w3 => self.entry.w3_binding orelse self.entry.fused_binding,
            .w13 => self.entry.fused_binding,
            else => null,
        };
        return if (b) |v| @as(usize, v) else null;
    }

    /// Decode a logical projection to dense f32. `.w1` is gate, `.w2` down, `.w3` up.
    /// For Inkling stacked `w13`, `.w1`/`.w3` de-interleave even/odd rows; for fused
    /// `gate_up_proj`, `.w1`/`.w3` take the first/second contiguous halves.
    pub fn decode(self: ExpertView, proj: Projection, allocator: std.mem.Allocator) !DenseMatrix {
        const b_idx: u32 = switch (proj) {
            .w1 => self.entry.w1_binding orelse self.entry.fused_binding orelse return error.MissingProjection,
            .w2 => self.entry.w2_binding orelse return error.MissingProjection,
            .w3 => self.entry.w3_binding orelse self.entry.fused_binding orelse return error.MissingProjection,
            .w13 => self.entry.fused_binding orelse return error.MissingProjection,
            else => return error.UnsupportedProjection,
        };
        const binding = &self.source.bindings[b_idx];
        var selection: RowSelection = .all_rows;
        if (proj != .w13 and proj != binding.projection) {
            if (binding.projection == .gate_up_proj) {
                selection = switch (proj) {
                    .w1 => .first_half,
                    .w3 => .second_half,
                    else => return error.UnsupportedProjection,
                };
            } else if (binding.projection == .w13) {
                selection = switch (proj) {
                    .w1 => .even_rows,
                    .w3 => .odd_rows,
                    else => return error.UnsupportedProjection,
                };
            } else {
                return error.UnsupportedProjection;
            }
        }
        var ctx: ?usize = null;
        if (binding.stacked) {
            ctx = self.expert;
        } else if (binding.expert) |be| {
            if (be != self.expert) return error.ExpertBindingMismatch;
        } else if (binding.role == .routed_expert) {
            return error.NotExpertBinding;
        }
        return self.source.decodeBindingRows(binding, ctx, selection, allocator);
    }
};

pub const ExpertIterator = struct {
    source: *const Source,
    layer: usize,
    entries: []const ExpertEntry,
    pos: usize = 0,

    pub fn next(self: *ExpertIterator) ?ExpertView {
        if (self.pos >= self.entries.len) return null;
        const entry = self.entries[self.pos];
        self.pos += 1;
        return .{
            .source = self.source,
            .layer = self.layer,
            .expert = entry.expert,
            .entry = entry,
        };
    }
};

const RowSelection = enum {
    all_rows,
    first_half,
    second_half,
    even_rows,
    odd_rows,

    fn sourceRow(self: RowSelection, out_row: usize, rows: usize) usize {
        return switch (self) {
            .all_rows, .first_half => out_row,
            .second_half => out_row + rows / 2,
            .even_rows => out_row * 2,
            .odd_rows => out_row * 2 + 1,
        };
    }
};

const LayerBuild = struct {
    layer: usize,
    experts: std.AutoArrayHashMapUnmanaged(usize, ExpertEntry) = .empty,
};

const LayerGrid = struct {
    a: std.mem.Allocator,
    list: std.ArrayList(LayerBuild) = .empty,
    index: std.AutoHashMapUnmanaged(usize, usize) = .empty,

    fn ensure(self: *LayerGrid, layer: usize) !void {
        if (self.index.contains(layer)) return;
        const idx = self.list.items.len;
        try self.list.append(self.a, .{ .layer = layer });
        try self.index.put(self.a, layer, idx);
    }

    fn get(self: *LayerGrid, layer: usize) ?*LayerBuild {
        const idx = self.index.get(layer) orelse return null;
        return &self.list.items[idx];
    }

    fn addExpertBinding(self: *LayerGrid, binding_idx: u32, binding: *const MatrixBinding) !void {
        const layer_id = binding.layer orelse return error.InvalidLayer;
        try self.ensure(layer_id);
        const lb = self.get(layer_id).?;
        if (binding.stacked) {
            var e: usize = 0;
            while (e < binding.num_experts) : (e += 1) {
                const gop = try lb.experts.getOrPut(self.a, e);
                if (!gop.found_existing) gop.value_ptr.* = .{ .expert = e };
                try setExpertBinding(gop.value_ptr, binding.projection, binding_idx);
            }
        } else {
            const eid = binding.expert orelse return error.MissingExpertIndex;
            const gop = try lb.experts.getOrPut(self.a, eid);
            if (!gop.found_existing) gop.value_ptr.* = .{ .expert = eid };
            try setExpertBinding(gop.value_ptr, binding.projection, binding_idx);
        }
    }
};

fn setExpertBinding(eb: *ExpertEntry, proj: Projection, idx: u32) !void {
    switch (proj) {
        .w1 => {
            if (eb.w1_binding != null or eb.fused_binding != null) return error.DuplicateProjection;
            eb.w1_binding = idx;
        },
        .w2 => {
            if (eb.w2_binding != null) return error.DuplicateProjection;
            eb.w2_binding = idx;
        },
        .w3 => {
            if (eb.w3_binding != null or eb.fused_binding != null) return error.DuplicateProjection;
            eb.w3_binding = idx;
        },
        .w13, .gate_up_proj => {
            if (eb.fused_binding != null or eb.w1_binding != null or eb.w3_binding != null) {
                return error.DuplicateProjection;
            }
            eb.fused_binding = idx;
        },
        .other => return error.UnknownProjection,
    }
}

fn isDenseMatrixRole(role: TensorRole) bool {
    return switch (role) {
        .attention, .shared_expert, .router, .embedding, .head, .other => true,
        else => false,
    };
}

fn openFileAny(io: std.Io, path: []const u8, options: std.Io.Dir.OpenFileOptions) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.openFileAbsolute(io, path, options);
    return std.Io.Dir.cwd().openFile(io, path, options);
}

fn readFileRangeAlloc(allocator: std.mem.Allocator, io: std.Io, path: []const u8, offset: u64, len: usize, max_bytes: usize) ![]u8 {
    if (len > max_bytes) return error.FileTooBig;
    var file = try openFileAny(io, path, .{});
    defer file.close(io);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);
    const n = try file.readPositionalAll(io, buf, offset);
    if (n != len) return error.TruncatedSafetensors;
    return buf;
}

fn readWholeFileTracked(allocator: std.mem.Allocator, io: std.Io, path: []const u8, max_bytes: usize) ![]u8 {
    var file = try openFileAny(io, path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file) return error.NotAFile;
    if (st.size < 0 or st.size > max_bytes or st.size > std.math.maxInt(usize)) return error.FileTooBig;
    const len: usize = @intCast(st.size);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);
    const n = try file.readPositionalAll(io, buf, 0);
    if (n != len) return error.TruncatedSafetensors;
    return buf;
}

const ParsedShardHeader = struct {
    allocator: std.mem.Allocator,
    header_buf: []u8,
    parsed: std.json.Parsed(std.json.Value),
    file_size: usize,
    payload_start: usize,
    header_len: usize,

    fn deinit(self: *ParsedShardHeader) void {
        self.parsed.deinit();
        self.allocator.free(self.header_buf);
        self.* = undefined;
    }
};

fn openShardHeader(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !ParsedShardHeader {
    var file = try openFileAny(io, path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file) return error.InvalidSafetensors;
    if (st.size < 8 or st.size > std.math.maxInt(usize)) return error.InvalidSafetensors;
    const file_size: usize = @intCast(st.size);
    var len_buf: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &len_buf, 0) != 8) return error.InvalidSafetensors;
    const header_len_u64 = std.mem.readInt(u64, &len_buf, .little);
    if (header_len_u64 > file_size - 8) return error.InvalidSafetensors;
    const header_len: usize = @intCast(header_len_u64);
    if (header_len > MAX_HEADER_BYTES) return error.HeaderTooLarge;
    const header_buf = try allocator.alloc(u8, header_len);
    errdefer allocator.free(header_buf);
    const n = try file.readPositionalAll(io, header_buf, 8);
    if (n != header_len) return error.InvalidSafetensors;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, header_buf, .{}) catch |err| switch (err) {
        error.DuplicateField => return error.DuplicateTensor,
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidSafetensors,
    };
    errdefer parsed.deinit();
    if (parsed.value != .object) return error.InvalidSafetensors;
    return .{
        .allocator = allocator,
        .header_buf = header_buf,
        .parsed = parsed,
        .file_size = file_size,
        .payload_start = 8 + header_len,
        .header_len = header_len,
    };
}

fn parseTensorMeta(obj: std.json.ObjectMap, payload_len: usize, allocator: std.mem.Allocator) !TensorMeta {
    _ = allocator;
    const dtype_val = obj.get("dtype") orelse return error.InvalidSafetensors;
    const dtype_str = switch (dtype_val) {
        .string => |s| s,
        else => return error.InvalidSafetensors,
    };
    const dtype = DType.fromStr(dtype_str) catch return error.UnsupportedDType;
    const shape_val = obj.get("shape") orelse return error.InvalidSafetensors;
    const shape_arr = switch (shape_val) {
        .array => |a| a,
        else => return error.InvalidSafetensors,
    };
    if (shape_arr.items.len > MAX_RANK) return error.UnsupportedShapeRank;
    var meta = TensorMeta{ .dtype = dtype };
    var numel: usize = 1;
    for (shape_arr.items, 0..) |dim_v, idx| {
        const dim_i = switch (dim_v) {
            .integer => |v| v,
            else => return error.InvalidSafetensors,
        };
        if (dim_i < 0) return error.InvalidSafetensors;
        const dim = std.math.cast(usize, dim_i) orelse return error.InvalidSafetensors;
        meta.shape[idx] = dim;
        numel = std.math.mul(usize, numel, dim) catch return error.InvalidSafetensors;
    }
    meta.ndim = @intCast(shape_arr.items.len);
    const off_val = obj.get("data_offsets") orelse return error.InvalidSafetensors;
    const off_arr = switch (off_val) {
        .array => |a| a,
        else => return error.InvalidSafetensors,
    };
    if (off_arr.items.len != 2) return error.InvalidSafetensors;
    const start_i = switch (off_arr.items[0]) {
        .integer => |v| v,
        else => return error.InvalidSafetensors,
    };
    const end_i = switch (off_arr.items[1]) {
        .integer => |v| v,
        else => return error.InvalidSafetensors,
    };
    if (start_i < 0 or end_i < start_i) return error.InvalidSafetensors;
    const start = std.math.cast(usize, start_i) orelse return error.InvalidSafetensors;
    const end = std.math.cast(usize, end_i) orelse return error.InvalidSafetensors;
    if (end > payload_len) return error.InvalidSafetensors;
    const expected = std.math.mul(usize, numel, dtype.byteSize()) catch return error.InvalidTensorSize;
    if (end - start != expected) return error.InvalidTensorSize;
    meta.data_offset = start;
    meta.data_len = end - start;
    return meta;
}

fn isSafeShardName(name: []const u8) bool {
    if (name.len == 0 or name[0] == '/' or std.mem.eql(u8, name, ".")) return false;
    if (!std.mem.endsWith(u8, name, ".safetensors")) return false;
    var it = std.mem.splitScalar(u8, name, '/');
    while (it.next()) |comp| {
        if (std.mem.eql(u8, comp, "..")) return false;
    }
    return true;
}

fn loadIndex(
    a: std.mem.Allocator,
    scratch: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    index_path: []const u8,
    stats: *ReadStats,
    shard_list: *std.ArrayList(Shard),
    entry_list: *std.ArrayList(Entry),
    name_map: *std.StringHashMapUnmanaged(usize),
) !void {
    const idx_bytes = try readWholeFileTracked(scratch, io, index_path, MAX_INDEX_BYTES);
    defer scratch.free(idx_bytes);
    stats.index_bytes_read += idx_bytes.len;
    var parsed = std.json.parseFromSlice(std.json.Value, scratch, idx_bytes, .{}) catch |err| switch (err) {
        error.DuplicateField => return error.DuplicateTensor,
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidIndex,
    };
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidIndex,
    };
    const wm_val = root.get("weight_map") orelse return error.InvalidIndex;
    const wm = switch (wm_val) {
        .object => |o| o,
        else => return error.InvalidIndex,
    };
    if (wm.count() == 0) return error.InvalidIndex;

    var shard_map: std.StringHashMapUnmanaged(usize) = .empty;
    var it = wm.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        if (name.len == 0) return error.InvalidIndex;
        const shard_val = kv.value_ptr.*;
        const shard_name_str = switch (shard_val) {
            .string => |s| s,
            else => return error.InvalidIndex,
        };
        if (!isSafeShardName(shard_name_str)) return error.InvalidIndex;
        const shard_idx: usize = blk: {
            if (shard_map.get(shard_name_str)) |idx| break :blk idx;
            const shard_name = try a.dupe(u8, shard_name_str);
            const shard_path = try std.fs.path.join(a, &.{ dir_path, shard_name });
            const idx = shard_list.items.len;
            try shard_list.append(a, .{ .name = shard_name, .path = shard_path });
            try shard_map.put(a, shard_name, idx);
            break :blk idx;
        };
        const name_dup = try a.dupe(u8, name);
        const entry_idx = entry_list.items.len;
        if (name_map.contains(name_dup)) return error.DuplicateTensor;
        try entry_list.append(a, .{
            .name = name_dup,
            .shard = @intCast(shard_idx),
        });
        try name_map.put(a, name_dup, entry_idx);
    }
}

const WeightSuffixKind = enum { dot, underscore };
const WeightParts = struct {
    base: []const u8,
    kind: WeightSuffixKind,
};

fn stripWeightSuffix(name: []const u8) ?WeightParts {
    if (std.mem.endsWith(u8, name, ".weight")) {
        return .{ .base = name[0 .. name.len - ".weight".len], .kind = .dot };
    }
    if (std.mem.endsWith(u8, name, "_weight")) {
        return .{ .base = name[0 .. name.len - "_weight".len], .kind = .underscore };
    }
    return null;
}

const DottedNumber = struct {
    start: usize,
    value: usize,
    after: usize,
};

fn findDottedNumber(name: []const u8, prefix: []const u8) ?DottedNumber {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, name, pos, prefix)) |idx| {
        if (idx == 0 or name[idx - 1] == '.') {
            const ds = idx + prefix.len;
            var de = ds;
            while (de < name.len and std.ascii.isDigit(name[de])) de += 1;
            if (de > ds and (de == name.len or name[de] == '.')) {
                const val_opt = std.fmt.parseInt(usize, name[ds..de], 10) catch null;
                if (val_opt) |val| {
                    return .{ .start = idx, .value = val, .after = de };
                }
            }
        }
        pos = idx + 1;
    }
    return null;
}

fn hasSegment(name: []const u8, wanted: []const u8) bool {
    var it = std.mem.splitScalar(u8, name, '.');
    while (it.next()) |seg| {
        if (std.mem.eql(u8, seg, wanted)) return true;
    }
    return false;
}

fn segmentStartsWith(name: []const u8, prefix: []const u8) bool {
    var it = std.mem.splitScalar(u8, name, '.');
    while (it.next()) |seg| {
        if (std.mem.startsWith(u8, seg, prefix)) return true;
    }
    return false;
}

fn classifyPart(name: []const u8) TensorPart {
    if (std.mem.endsWith(u8, name, "_outer_scale_denominator") or
        std.mem.endsWith(u8, name, ".outer_scale_denominator") or
        std.mem.endsWith(u8, name, ".denominator") or
        std.mem.endsWith(u8, name, "_denominator"))
    {
        return .denominator;
    }
    if (std.mem.endsWith(u8, name, "_amax") or std.mem.endsWith(u8, name, ".amax")) return .amax;
    if (std.mem.endsWith(u8, name, ".weight_scale_2") or
        std.mem.endsWith(u8, name, ".scale_2") or
        std.mem.endsWith(u8, name, "_scale_2"))
    {
        return .global_scale;
    }
    if (std.mem.endsWith(u8, name, "_scale") or
        std.mem.endsWith(u8, name, "_scale_inv") or
        std.mem.endsWith(u8, name, ".scale") or
        std.mem.endsWith(u8, name, ".scale_inv") or
        std.mem.endsWith(u8, name, ".weight_scale") or
        std.mem.endsWith(u8, name, ".weight_scale_inv") or
        std.mem.endsWith(u8, name, ".scales"))
    {
        return .scale;
    }
    if (std.mem.endsWith(u8, name, ".weight") or std.mem.endsWith(u8, name, "_weight")) return .weight;
    if (std.mem.endsWith(u8, name, ".bias") or std.mem.endsWith(u8, name, "_bias")) return .bias;
    return .other;
}

fn lastSegment(base: []const u8) []const u8 {
    if (std.mem.lastIndexOfScalar(u8, base, '.')) |idx| return base[idx + 1 ..];
    return base;
}

fn parseProjection(name: []const u8) Projection {
    const parts = stripWeightSuffix(name) orelse return .other;
    const tail = lastSegment(parts.base);
    if (std.mem.eql(u8, tail, "w1") or std.mem.eql(u8, tail, "gate_proj") or std.mem.eql(u8, tail, "gate")) return .w1;
    if (std.mem.eql(u8, tail, "w2") or std.mem.eql(u8, tail, "down_proj") or std.mem.eql(u8, tail, "down")) return .w2;
    if (std.mem.eql(u8, tail, "w3") or std.mem.eql(u8, tail, "up_proj") or std.mem.eql(u8, tail, "up")) return .w3;
    if (std.mem.eql(u8, tail, "w13")) return .w13;
    if (std.mem.eql(u8, tail, "gate_up_proj") or std.mem.eql(u8, tail, "gate_up")) return .gate_up_proj;
    return .other;
}

fn classifyName(name: []const u8) TensorClassification {
    var cls = TensorClassification{ .part = classifyPart(name) };
    const starts_vision = std.mem.startsWith(u8, name, "vision.") or hasSegment(name, "visual");
    const starts_aligner = std.mem.startsWith(u8, name, "aligner.");
    const has_mtp = std.mem.startsWith(u8, name, "mtp.") or hasSegment(name, "mtp");
    const has_engram = hasSegment(name, "engram");

    if (starts_vision) {
        cls.role = .vision;
        return cls;
    }
    if (starts_aligner) {
        cls.role = .aligner;
        return cls;
    }
    if (has_mtp) {
        cls.role = .mtp;
        return cls;
    }
    if (has_engram) {
        cls.role = .engram;
        if (findDottedNumber(name, "layers.")) |ls| cls.layer = ls.value;
        return cls;
    }

    if (findDottedNumber(name, "layers.")) |ls| {
        cls.layer = ls.value;
        var rest = name[ls.after..];
        if (rest.len > 0 and rest[0] == '.') rest = rest[1..];
        if (hasSegment(rest, "shared_experts") or hasSegment(rest, "shared_expert")) {
            cls.role = .shared_expert;
            cls.projection = parseProjection(name);
        } else if (hasSegment(rest, "experts")) {
            cls.role = .routed_expert;
            cls.projection = parseProjection(name);
            if (findDottedNumber(rest, "experts.")) |es| cls.expert = es.value;
        } else if (hasSegment(rest, "attn") or hasSegment(rest, "self_attn") or
            hasSegment(rest, "attention") or hasSegment(rest, "mla") or
            hasSegment(rest, "indexer") or hasSegment(rest, "compressor"))
        {
            cls.role = .attention;
        } else if (hasSegment(rest, "gate") or hasSegment(rest, "router")) {
            cls.role = .router;
        } else if (hasSegment(rest, "norm") or segmentStartsWith(rest, "norm") or
            segmentEndsWith(rest, "_norm") or segmentEndsWith(rest, "norm"))
        {
            cls.role = .norm;
        } else {
            cls.role = .other;
        }
        return cls;
    }

    if (hasSegment(name, "norm") or segmentStartsWith(name, "norm") or segmentEndsWith(name, "_norm")) {
        cls.role = .norm;
    } else if (hasSegment(name, "lm_head") or hasSegment(name, "unembed") or hasSegment(name, "head")) {
        cls.role = .head;
    } else if (hasSegment(name, "embed") or hasSegment(name, "embed_tokens") or
        hasSegment(name, "embedding") or segmentStartsWith(name, "embed_"))
    {
        cls.role = .embedding;
    }
    return cls;
}

fn segmentEndsWith(name: []const u8, suffix: []const u8) bool {
    var it = std.mem.splitScalar(u8, name, '.');
    while (it.next()) |seg| {
        if (std.mem.endsWith(u8, seg, suffix)) return true;
    }
    return false;
}

fn isDeepseekName(name: []const u8) bool {
    return std.mem.indexOf(u8, name, "ffn.experts") != null or
        std.mem.indexOf(u8, name, "ffn.shared_experts") != null or
        std.mem.indexOf(u8, name, "attn.wq_a") != null or
        std.mem.indexOf(u8, name, "attn.wkv") != null;
}

fn isInklingName(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "model.llm.") or
        std.mem.startsWith(u8, name, "model.language_model.") or
        std.mem.indexOf(u8, name, "mlp.experts.w13_weight") != null or
        std.mem.indexOf(u8, name, "mlp.experts.w2_weight") != null;
}

const PairHits = struct {
    scale: [8][]const u8 = undefined,
    scale_len: usize = 0,
    amax: [8][]const u8 = undefined,
    amax_len: usize = 0,
    denom: [8][]const u8 = undefined,
    denom_len: usize = 0,
    global: [8][]const u8 = undefined,
    global_len: usize = 0,
};

fn addHit(
    name_map: *const std.StringHashMapUnmanaged(usize),
    comptime fmt: []const u8,
    args: anytype,
    hits: *[8][]const u8,
    len: *usize,
) !void {
    var buf: [512]u8 = undefined;
    const candidate = std.fmt.bufPrint(&buf, fmt, args) catch return error.NameTooLong;
    const key = name_map.getKey(candidate) orelse return;
    for (hits[0..len.*]) |existing| {
        if (std.mem.eql(u8, existing, key)) return;
    }
    if (len.* >= hits.len) return error.TooManyScaleCandidates;
    hits[len.*] = key;
    len.* += 1;
}

fn findPairHits(weight_name: []const u8, parts: WeightParts, name_map: *const std.StringHashMapUnmanaged(usize)) !PairHits {
    var hits = PairHits{};
    const base = parts.base;
    switch (parts.kind) {
        .dot => {
            try addHit(name_map, "{s}.scale", .{base}, &hits.scale, &hits.scale_len);
            try addHit(name_map, "{s}.weight_scale", .{base}, &hits.scale, &hits.scale_len);
            try addHit(name_map, "{s}.weight_scale_inv", .{base}, &hits.scale, &hits.scale_len);
            try addHit(name_map, "{s}.scale_inv", .{base}, &hits.scale, &hits.scale_len);
            try addHit(name_map, "{s}.scales", .{base}, &hits.scale, &hits.scale_len);

            try addHit(name_map, "{s}.amax", .{base}, &hits.amax, &hits.amax_len);
            try addHit(name_map, "{s}.weight_amax", .{base}, &hits.amax, &hits.amax_len);
            try addHit(name_map, "{s}_amax", .{weight_name}, &hits.amax, &hits.amax_len);

            try addHit(name_map, "{s}.outer_scale_denominator", .{base}, &hits.denom, &hits.denom_len);
            try addHit(name_map, "{s}.denominator", .{base}, &hits.denom, &hits.denom_len);
            try addHit(name_map, "{s}_outer_scale_denominator", .{weight_name}, &hits.denom, &hits.denom_len);

            try addHit(name_map, "{s}.weight_scale_2", .{base}, &hits.global, &hits.global_len);
            try addHit(name_map, "{s}.scale_2", .{base}, &hits.global, &hits.global_len);
        },
        .underscore => {
            try addHit(name_map, "{s}_scale", .{weight_name}, &hits.scale, &hits.scale_len);
            try addHit(name_map, "{s}.scale", .{base}, &hits.scale, &hits.scale_len);
            try addHit(name_map, "{s}.weight_scale", .{base}, &hits.scale, &hits.scale_len);
            try addHit(name_map, "{s}_scale_inv", .{weight_name}, &hits.scale, &hits.scale_len);
            try addHit(name_map, "{s}.weight_scale_inv", .{base}, &hits.scale, &hits.scale_len);

            try addHit(name_map, "{s}_amax", .{weight_name}, &hits.amax, &hits.amax_len);
            try addHit(name_map, "{s}.amax", .{base}, &hits.amax, &hits.amax_len);
            try addHit(name_map, "{s}.weight_amax", .{base}, &hits.amax, &hits.amax_len);

            try addHit(name_map, "{s}_outer_scale_denominator", .{weight_name}, &hits.denom, &hits.denom_len);
            try addHit(name_map, "{s}.outer_scale_denominator", .{base}, &hits.denom, &hits.denom_len);
            try addHit(name_map, "{s}.denominator", .{base}, &hits.denom, &hits.denom_len);

            try addHit(name_map, "{s}_scale_2", .{weight_name}, &hits.global, &hits.global_len);
            try addHit(name_map, "{s}.weight_scale_2", .{base}, &hits.global, &hits.global_len);
        },
    }
    return hits;
}

fn isQuantizedDtype(dtype: DType) bool {
    return switch (dtype) {
        .i8, .u8, .f8_e4m3 => true,
        else => false,
    };
}

fn buildBindingForWeight(
    entries: []const Entry,
    name_map: *const std.StringHashMapUnmanaged(usize),
    entry_idx: usize,
) !?MatrixBinding {
    const entry = &entries[entry_idx];
    const cls = entry.cls;
    if (cls.part != .weight) return null;
    const parts = stripWeightSuffix(entry.name) orelse return null;
    const meta = &entry.meta;
    const quantized = isQuantizedDtype(meta.dtype);
    if (!quantized and meta.ndim != 2) return null;

    const hits = try findPairHits(entry.name, parts, name_map);

    if (!quantized) {
        // Unquantized matrices (BF16/FP16/FP32 dense tensors, router, embeddings) are
        // decoded directly; sibling scalar `.scale` parameters on unrelated modules are
        // ignored when they are not a quantization pair for this weight.
        const format: QuantFormat = switch (meta.dtype) {
            .bf16 => .bf16,
            .f16 => .f16,
            .f32 => .f32,
            else => return error.UnsupportedWeightDtype,
        };
        const rows = meta.shape[0];
        const cols = meta.shape[1];
        if (rows == 0 or cols == 0) return error.InvalidWeightShape;
        if (cls.role == .routed_expert) {
            if (cls.layer == null) return error.InvalidLayer;
            if (cls.expert == null) return error.MissingExpertIndex;
        }
        if ((cls.role == .routed_expert or cls.role == .shared_expert) and cls.projection == .other) {
            return error.UnknownProjection;
        }
        if ((cls.projection == .w13 or cls.projection == .gate_up_proj) and rows % 2 != 0) {
            return error.InvalidFusedProjectionShape;
        }
        return MatrixBinding{
            .weight_name = entry.name,
            .format = format,
            .role = cls.role,
            .projection = if (cls.role == .routed_expert or cls.role == .shared_expert) cls.projection else .other,
            .layer = cls.layer,
            .expert = cls.expert,
            .stacked = false,
            .num_experts = 1,
            .rows = rows,
            .cols = cols,
            .interleaved_w13 = cls.projection == .w13,
        };
    }

    // Quantized weight: exactly one block-scale tensor must exist.
    if (hits.scale_len == 0) return error.MissingScalePair;
    if (hits.scale_len > 1) return error.DuplicateScalePair;

    const scale_idx = name_map.get(hits.scale[0]) orelse return error.MissingScalePair;
    const scale_meta = &entries[scale_idx].meta;

    const format: QuantFormat = switch (meta.dtype) {
        .f8_e4m3 => blk: {
            if (scale_meta.dtype != .u8 and scale_meta.dtype != .i8 and scale_meta.dtype != .f8_e8m0) {
                return error.UnsupportedScaleDtype;
            }
            break :blk .mxfp8;
        },
        .i8, .u8 => blk: {
            switch (scale_meta.dtype) {
                .f8_e4m3 => break :blk .nvfp4,
                .u8, .i8, .f8_e8m0 => break :blk .mxfp4,
                else => return error.UnsupportedScaleDtype,
            }
        },
        else => return error.UnsupportedWeightDtype,
    };

    var stacked = false;
    var num_experts: usize = 1;
    var rows: usize = 0;
    var stored_cols: usize = 0;
    if (meta.ndim == 2) {
        rows = meta.shape[0];
        stored_cols = meta.shape[1];
    } else if (meta.ndim == 3) {
        stacked = true;
        num_experts = meta.shape[0];
        rows = meta.shape[1];
        stored_cols = meta.shape[2];
    } else return error.InvalidWeightShape;
    if (rows == 0 or stored_cols == 0 or num_experts == 0) return error.InvalidWeightShape;

    const cols = switch (format) {
        .mxfp4, .nvfp4 => std.math.mul(usize, stored_cols, 2) catch return error.InvalidWeightShape,
        else => stored_cols,
    };
    const block_col: usize = switch (format) {
        .nvfp4 => NVFP4_BLOCK,
        else => MXFP8_BLOCK,
    };
    if (cols % block_col != 0) return error.InvalidWeightShape;

    var scale_rows: usize = 0;
    var scale_cols: usize = 0;
    if (stacked) {
        if (scale_meta.ndim != 3 or scale_meta.shape[0] != num_experts) return error.ScaleShapeMismatch;
        scale_rows = scale_meta.shape[1];
        scale_cols = scale_meta.shape[2];
    } else {
        if (scale_meta.ndim != 2) return error.ScaleShapeMismatch;
        scale_rows = scale_meta.shape[0];
        scale_cols = scale_meta.shape[1];
    }
    if (scale_cols != cols / block_col) return error.ScaleShapeMismatch;

    var scale_row_block: usize = 1;
    if (scale_rows != rows) {
        if (format == .mxfp8) {
            const need_rows = (rows + MXFP8_BLOCK - 1) / MXFP8_BLOCK;
            if (scale_rows != need_rows) return error.ScaleShapeMismatch;
            scale_row_block = MXFP8_BLOCK;
        } else {
            return error.ScaleShapeMismatch;
        }
    }

    if (cls.role == .routed_expert) {
        if (cls.layer == null) return error.InvalidLayer;
        if (stacked) {
            if (cls.expert != null) return error.InvalidExpertLayout;
        } else if (cls.expert == null) {
            return error.MissingExpertIndex;
        }
    }
    if ((cls.role == .routed_expert or cls.role == .shared_expert) and cls.projection == .other) {
        return error.UnknownProjection;
    }
    if ((cls.projection == .w13 or cls.projection == .gate_up_proj) and rows % 2 != 0) {
        return error.InvalidFusedProjectionShape;
    }

    var amax_name: ?[]const u8 = null;
    var denominator_name: ?[]const u8 = null;
    var global_scale_name: ?[]const u8 = null;
    if (format == .nvfp4) {
        if (hits.amax_len > 1 or hits.global_len > 1 or hits.denom_len > 1) return error.DuplicateScalePair;
        if (hits.amax_len + hits.global_len > 1) return error.DuplicateScalePair;
        if (hits.amax_len == 1) {
            if (hits.global_len != 0) return error.DuplicateScalePair;
            if (hits.denom_len == 0) return error.MissingScalePair;
            const amax_entry = &entries[name_map.get(hits.amax[0]) orelse return error.MissingScalePair];
            const denom_entry = &entries[name_map.get(hits.denom[0]) orelse return error.MissingScalePair];
            if (!amax_entry.meta.dtype.isFloating() or !denom_entry.meta.dtype.isFloating()) {
                return error.InvalidScalePair;
            }
            const amax_numel = amax_entry.meta.numel();
            const expected_amax: usize = if (stacked) num_experts else 1;
            if (amax_numel != expected_amax) return error.InvalidScalePair;
            if (denom_entry.meta.numel() != 1) return error.InvalidScalePair;
            amax_name = hits.amax[0];
            denominator_name = hits.denom[0];
        } else if (hits.global_len == 1) {
            if (hits.denom_len != 0) return error.DuplicateScalePair;
            const g_entry = &entries[name_map.get(hits.global[0]) orelse return error.MissingScalePair];
            if (!g_entry.meta.dtype.isFloating()) return error.InvalidScalePair;
            const gnumel = g_entry.meta.numel();
            if (!(gnumel == 1 or (stacked and gnumel == num_experts))) return error.InvalidScalePair;
            global_scale_name = hits.global[0];
        } else {
            return error.MissingScalePair;
        }
    } else {
        if (hits.amax_len + hits.denom_len + hits.global_len != 0) return error.InvalidScalePair;
    }

    return MatrixBinding{
        .weight_name = entry.name,
        .scale_name = hits.scale[0],
        .amax_name = amax_name,
        .denominator_name = denominator_name,
        .global_scale_name = global_scale_name,
        .format = format,
        .role = cls.role,
        .projection = if (cls.role == .routed_expert or cls.role == .shared_expert) cls.projection else .other,
        .layer = cls.layer,
        .expert = cls.expert,
        .stacked = stacked,
        .num_experts = num_experts,
        .rows = rows,
        .cols = cols,
        .scale_row_block = scale_row_block,
        .scale_col_block = block_col,
        .scale_rows = scale_rows,
        .scale_cols = scale_cols,
        .interleaved_w13 = cls.projection == .w13,
    };
}

fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn e4m3ToF32(byte: u8) f32 {
    const sign: u32 = if ((byte & 0x80) != 0) 0x80000000 else 0;
    const exp: u32 = (byte >> 3) & 0x0F;
    const mant: u32 = byte & 0x07;
    if (exp == 0x0F and mant == 0x07) return std.math.nan(f32);
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign);
        // Subnormal: mant / 8 * 2^-6 = mant * 2^-9.
        const val: f32 = @as(f32, @floatFromInt(mant)) * (1.0 / 512.0);
        return if (sign != 0) -val else val;
    }
    // E4M3 bias is 7; F32 exponent field = exp - 7 + 127 = exp + 120.
    const fbits: u32 = sign | ((exp + 120) << 23) | (mant << 20);
    return @bitCast(fbits);
}

fn ue8m0ToF32(byte: u8) !f32 {
    if (byte == 0xFF) return error.InvalidUe8m0Scale;
    if (byte == 0) return @bitCast(@as(u32, 0x00400000)); // 2^-127, f32 subnormal
    const bits: u32 = @as(u32, byte) << 23;
    return @bitCast(bits);
}

fn decodeMxfp4(
    binding: *const MatrixBinding,
    selection: RowSelection,
    weight_bytes: []const u8,
    scale_bytes: []const u8,
    out: []f32,
) !void {
    const rows = binding.rows;
    const cols = binding.cols;
    const out_rows = out.len / cols;
    if (cols % MXFP4_BLOCK != 0) return error.InvalidWeightShape;
    const packed_cols = cols / 2;
    const scale_cols = cols / MXFP4_BLOCK;
    if (scale_cols != binding.scale_cols) return error.ScaleShapeMismatch;
    if (weight_bytes.len < rows * packed_cols) return error.InvalidTensorSize;
    if (scale_bytes.len < binding.scale_rows * scale_cols) return error.ScaleShapeMismatch;

    for (0..out_rows) |orow| {
        const src_row = selection.sourceRow(orow, rows);
        const scale_row = src_row / binding.scale_row_block;
        if (scale_row >= binding.scale_rows) return error.ScaleShapeMismatch;
        const w_row = weight_bytes[src_row * packed_cols ..][0..packed_cols];
        const s_row = scale_bytes[scale_row * scale_cols ..][0..scale_cols];
        const out_row = out[orow * cols ..][0..cols];
        const bytes_per_block = MXFP4_BLOCK / 2;
        for (0..scale_cols) |b| {
            const scale = try ue8m0ToF32(s_row[b]);
            const w_block = w_row[b * bytes_per_block ..][0..bytes_per_block];
            const o_block = out_row[b * MXFP4_BLOCK ..][0..MXFP4_BLOCK];
            for (w_block, 0..) |byte, k| {
                o_block[k * 2] = FP4_VALUES[byte & 0x0F] * scale;
                o_block[k * 2 + 1] = FP4_VALUES[(byte >> 4) & 0x0F] * scale;
            }
        }
    }
}

fn decodeMxfp8(
    binding: *const MatrixBinding,
    selection: RowSelection,
    weight_bytes: []const u8,
    scale_bytes: []const u8,
    out: []f32,
) !void {
    const rows = binding.rows;
    const cols = binding.cols;
    const out_rows = out.len / cols;
    if (cols % MXFP8_BLOCK != 0) return error.InvalidWeightShape;
    const scale_cols = cols / MXFP8_BLOCK;
    if (scale_cols != binding.scale_cols) return error.ScaleShapeMismatch;
    if (weight_bytes.len < rows * cols) return error.InvalidTensorSize;
    if (scale_bytes.len < binding.scale_rows * scale_cols) return error.ScaleShapeMismatch;

    for (0..out_rows) |orow| {
        const src_row = selection.sourceRow(orow, rows);
        const scale_row = src_row / binding.scale_row_block;
        if (scale_row >= binding.scale_rows) return error.ScaleShapeMismatch;
        const w_row = weight_bytes[src_row * cols ..][0..cols];
        const s_row = scale_bytes[scale_row * scale_cols ..][0..scale_cols];
        const out_row = out[orow * cols ..][0..cols];
        for (0..scale_cols) |b| {
            const scale = try ue8m0ToF32(s_row[b]);
            const w_block = w_row[b * MXFP8_BLOCK ..][0..MXFP8_BLOCK];
            const o_block = out_row[b * MXFP8_BLOCK ..][0..MXFP8_BLOCK];
            for (w_block, 0..) |code, k| {
                o_block[k] = e4m3ToF32(code) * scale;
            }
        }
    }
}

fn decodeNvfp4(
    binding: *const MatrixBinding,
    selection: RowSelection,
    weight_bytes: []const u8,
    scale_bytes: []const u8,
    global: f32,
    out: []f32,
) !void {
    const rows = binding.rows;
    const cols = binding.cols;
    const out_rows = out.len / cols;
    if (cols % NVFP4_BLOCK != 0) return error.InvalidWeightShape;
    const packed_cols = cols / 2;
    const scale_cols = cols / NVFP4_BLOCK;
    if (scale_cols != binding.scale_cols) return error.ScaleShapeMismatch;
    if (weight_bytes.len < rows * packed_cols) return error.InvalidTensorSize;
    if (scale_bytes.len < binding.scale_rows * scale_cols) return error.ScaleShapeMismatch;

    for (0..out_rows) |orow| {
        const src_row = selection.sourceRow(orow, rows);
        const scale_row = src_row / binding.scale_row_block;
        if (scale_row >= binding.scale_rows) return error.ScaleShapeMismatch;
        const w_row = weight_bytes[src_row * packed_cols ..][0..packed_cols];
        const s_row = scale_bytes[scale_row * scale_cols ..][0..scale_cols];
        const out_row = out[orow * cols ..][0..cols];
        const bytes_per_block = NVFP4_BLOCK / 2;
        for (0..scale_cols) |b| {
            const block_scale = e4m3ToF32(s_row[b]) * global;
            const w_block = w_row[b * bytes_per_block ..][0..bytes_per_block];
            const o_block = out_row[b * NVFP4_BLOCK ..][0..NVFP4_BLOCK];
            for (w_block, 0..) |byte, k| {
                o_block[k * 2] = FP4_VALUES[byte & 0x0F] * block_scale;
                o_block[k * 2 + 1] = FP4_VALUES[(byte >> 4) & 0x0F] * block_scale;
            }
        }
    }
}

fn decodeDenseBits(
    binding: *const MatrixBinding,
    selection: RowSelection,
    weight_bytes: []const u8,
    out: []f32,
    dtype: DType,
) !void {
    const rows = binding.rows;
    const cols = binding.cols;
    const out_rows = out.len / cols;
    const elem_size = dtype.byteSize();
    const row_bytes = cols * elem_size;
    if (weight_bytes.len < rows * row_bytes) return error.InvalidTensorSize;
    for (0..out_rows) |orow| {
        const src_row = selection.sourceRow(orow, rows);
        const w_row = weight_bytes[src_row * row_bytes ..][0..row_bytes];
        const out_row = out[orow * cols ..][0..cols];
        switch (dtype) {
            .bf16 => {
                for (0..cols) |c| {
                    const bits = std.mem.readInt(u16, w_row[c * 2 ..][0..2], .little);
                    out_row[c] = bf16BitsToF32(bits);
                }
            },
            .f16 => {
                for (0..cols) |c| {
                    const bits = std.mem.readInt(u16, w_row[c * 2 ..][0..2], .little);
                    const h: f16 = @bitCast(bits);
                    out_row[c] = @floatCast(h);
                }
            },
            .f32 => {
                for (0..cols) |c| {
                    const bits = std.mem.readInt(u32, w_row[c * 4 ..][0..4], .little);
                    out_row[c] = @bitCast(bits);
                }
            },
            else => return error.UnsupportedWeightDtype,
        }
    }
}

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

const TestTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
};

const TestIndexEntry = struct {
    name: []const u8,
    shard: []const u8,
};

fn writeShardFile(
    dir: std.Io.Dir,
    io: std.Io,
    allocator: std.mem.Allocator,
    sub_path: []const u8,
    tensors: []const TestTensor,
) !void {
    var header = std.Io.Writer.Allocating.init(allocator);
    defer header.deinit();
    var jw: std.json.Stringify = .{ .writer = &header.writer, .options = .{} };
    try jw.beginObject();
    var off: usize = 0;
    for (tensors) |t| {
        try jw.objectField(t.name);
        try jw.beginObject();
        try jw.objectField("dtype");
        try jw.write(t.dtype);
        try jw.objectField("shape");
        try jw.beginArray();
        for (t.shape) |d| try jw.write(d);
        try jw.endArray();
        try jw.objectField("data_offsets");
        try jw.beginArray();
        try jw.write(off);
        try jw.write(off + t.data.len);
        try jw.endArray();
        try jw.endObject();
        off += t.data.len;
    }
    try jw.endObject();

    var body = std.Io.Writer.Allocating.init(allocator);
    defer body.deinit();
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @intCast(header.written().len), .little);
    try body.writer.writeAll(&len_buf);
    try body.writer.writeAll(header.written());
    for (tensors) |t| try body.writer.writeAll(t.data);
    try dir.writeFile(io, .{ .sub_path = sub_path, .data = body.written() });
}

fn writeIndexFile(
    dir: std.Io.Dir,
    io: std.Io,
    allocator: std.mem.Allocator,
    entries: []const TestIndexEntry,
) !void {
    var out = std.Io.Writer.Allocating.init(allocator);
    defer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer, .options = .{} };
    try jw.beginObject();
    try jw.objectField("metadata");
    try jw.beginObject();
    try jw.endObject();
    try jw.objectField("weight_map");
    try jw.beginObject();
    for (entries) |e| {
        try jw.objectField(e.name);
        try jw.write(e.shard);
    }
    try jw.endObject();
    try jw.endObject();
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = out.written() });
}

fn writeF32Le(buf: []u8, elem_idx: usize, value: f32) void {
    std.mem.writeInt(u32, buf[elem_idx * 4 ..][0..4], @bitCast(value), .little);
}

fn writeBf16Le(buf: []u8, elem_idx: usize, value: f32) void {
    const bits: u32 = @bitCast(value);
    std.mem.writeInt(u16, buf[elem_idx * 2 ..][0..2], @intCast(bits >> 16), .little);
}

fn approx(value: f32, expected: f32) !void {
    try std.testing.expectApproxEqAbs(expected, value, 0.0);
}

test "synthetic sharded checkpoint: MXFP4 experts and MXFP8 dense decode to expected values" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // MXFP4 expert w1: row 0 exercises all 16 E2M1 codes in low-nibble-first order.
    var w1_data: [32 * 16]u8 = undefined;
    @memset(&w1_data, 0x21);
    const e2m1_pairs = [_]u8{ 0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE };
    @memcpy(w1_data[0..8], &e2m1_pairs);
    @memcpy(w1_data[8..16], &e2m1_pairs);
    var w1_scale: [32]u8 = @splat(127);
    w1_scale[1] = 126; // 0.5
    const w_other_data: [32 * 16]u8 = @splat(0x21);
    const w_scale_all: [32]u8 = @splat(127);
    const shape_w = [_]usize{ 32, 16 };
    const shape_w_scale = [_]usize{ 32, 1 };

    // Dense MXFP8 attention: 32x32 scale blocks, two row-blocks and two K-blocks.
    var dense_data: [64 * 64]u8 = @splat(0x38);
    const row0_codes = [_]u8{ 0x38, 0x40, 0xB8, 0x30, 0x3C, 0x44, 0x3E, 0x7E };
    @memcpy(dense_data[0..row0_codes.len], &row0_codes);
    @memset(dense_data[32..64], 0x40);
    dense_data[32 * 64] = 0x38;
    const dense_scale = [_]u8{ 127, 128, 125, 126 };
    const shape_dense = [_]usize{ 64, 64 };
    const shape_dense_scale = [_]usize{ 2, 2 };

    // Shared expert MXFP8 with 32x32 row-block scale.
    const shared_data: [32 * 32]u8 = @splat(0x38);
    const shared_scale = [_]u8{128};
    const shape_shared = [_]usize{ 32, 32 };
    const shape_shared_scale = [_]usize{ 1, 1 };

    // BF16 router.
    var router_data: [2 * 32 * 2]u8 = @splat(0);
    writeBf16Le(&router_data, 0, 1.0);
    writeBf16Le(&router_data, 1, -2.5);
    writeBf16Le(&router_data, 2, 0.25);
    writeBf16Le(&router_data, 3, 0.0);
    const shape_router = [_]usize{ 2, 32 };

    try writeShardFile(tmp.dir, io, allocator, "model-00001-of-00002.safetensors", &.{
        .{ .name = "layers.0.ffn.experts.0.w1.weight", .dtype = "I8", .shape = &shape_w, .data = &w1_data },
        .{ .name = "layers.0.ffn.experts.0.w1.scale", .dtype = "U8", .shape = &shape_w_scale, .data = &w1_scale },
        .{ .name = "layers.0.ffn.experts.0.w2.weight", .dtype = "I8", .shape = &shape_w, .data = &w_other_data },
        .{ .name = "layers.0.ffn.experts.0.w2.scale", .dtype = "U8", .shape = &shape_w_scale, .data = &w_scale_all },
        .{ .name = "layers.0.ffn.experts.0.w3.weight", .dtype = "I8", .shape = &shape_w, .data = &w_other_data },
        .{ .name = "layers.0.ffn.experts.0.w3.scale", .dtype = "U8", .shape = &shape_w_scale, .data = &w_scale_all },
    });
    try writeShardFile(tmp.dir, io, allocator, "model-00002-of-00002.safetensors", &.{
        .{ .name = "layers.0.attn.wq_a.weight", .dtype = "F8_E4M3", .shape = &shape_dense, .data = &dense_data },
        .{ .name = "layers.0.attn.wq_a.scale", .dtype = "U8", .shape = &shape_dense_scale, .data = &dense_scale },
        .{ .name = "layers.0.ffn.shared_experts.w1.weight", .dtype = "F8_E4M3", .shape = &shape_shared, .data = &shared_data },
        .{ .name = "layers.0.ffn.shared_experts.w1.scale", .dtype = "U8", .shape = &shape_shared_scale, .data = &shared_scale },
        .{ .name = "layers.0.ffn.gate.weight", .dtype = "BF16", .shape = &shape_router, .data = &router_data },
    });
    try writeIndexFile(tmp.dir, io, allocator, &.{
        .{ .name = "layers.0.ffn.experts.0.w1.weight", .shard = "model-00001-of-00002.safetensors" },
        .{ .name = "layers.0.ffn.experts.0.w1.scale", .shard = "model-00001-of-00002.safetensors" },
        .{ .name = "layers.0.ffn.experts.0.w2.weight", .shard = "model-00001-of-00002.safetensors" },
        .{ .name = "layers.0.ffn.experts.0.w2.scale", .shard = "model-00001-of-00002.safetensors" },
        .{ .name = "layers.0.ffn.experts.0.w3.weight", .shard = "model-00001-of-00002.safetensors" },
        .{ .name = "layers.0.ffn.experts.0.w3.scale", .shard = "model-00001-of-00002.safetensors" },
        .{ .name = "layers.0.attn.wq_a.weight", .shard = "model-00002-of-00002.safetensors" },
        .{ .name = "layers.0.attn.wq_a.scale", .shard = "model-00002-of-00002.safetensors" },
        .{ .name = "layers.0.ffn.shared_experts.w1.weight", .shard = "model-00002-of-00002.safetensors" },
        .{ .name = "layers.0.ffn.shared_experts.w1.scale", .shard = "model-00002-of-00002.safetensors" },
        .{ .name = "layers.0.ffn.gate.weight", .shard = "model-00002-of-00002.safetensors" },
    });

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);

    var src = try Source.open(allocator, io, dir_path);
    defer src.deinit();

    try std.testing.expectEqual(ModelFamily.deepseek_v41, src.family());
    try std.testing.expectEqual(@as(usize, 1), src.layerCount());
    try std.testing.expectEqual(@as(usize, 0), src.layerIdAt(0));
    try std.testing.expectEqual(@as(usize, 1), try src.expertCount(0));
    try std.testing.expectEqual(@as(usize, 0), src.readStats().payload_bytes_read);
    try std.testing.expectEqual(@as(usize, 0), src.readStats().payload_reads);

    const w1_info = src.tensorInfo("layers.0.ffn.experts.0.w1.weight").?;
    try std.testing.expectEqual(TensorRole.routed_expert, w1_info.role);
    try std.testing.expectEqual(TensorPart.weight, w1_info.part);
    try std.testing.expectEqual(Projection.w1, w1_info.projection);
    try std.testing.expectEqual(@as(?usize, 0), w1_info.layer);
    try std.testing.expectEqual(@as(?usize, 0), w1_info.expert);
    try std.testing.expectEqual(TensorPart.scale, src.tensorInfo("layers.0.ffn.experts.0.w1.scale").?.part);
    try std.testing.expectEqual(TensorRole.attention, src.tensorInfo("layers.0.attn.wq_a.weight").?.role);
    try std.testing.expectEqual(TensorRole.shared_expert, src.tensorInfo("layers.0.ffn.shared_experts.w1.weight").?.role);
    try std.testing.expectEqual(Projection.w1, src.tensorInfo("layers.0.ffn.shared_experts.w1.weight").?.projection);
    try std.testing.expectEqual(TensorRole.router, src.tensorInfo("layers.0.ffn.gate.weight").?.role);

    const w1_binding = src.bindingForWeight("layers.0.ffn.experts.0.w1.weight").?;
    try std.testing.expectEqual(QuantFormat.mxfp4, w1_binding.format);
    try std.testing.expectEqual(@as(usize, 32), w1_binding.rows);
    try std.testing.expectEqual(@as(usize, 32), w1_binding.cols);
    try std.testing.expectEqualStrings("layers.0.ffn.experts.0.w1.scale", w1_binding.scale_name.?);

    const attn_binding = src.bindingForWeight("layers.0.attn.wq_a.weight").?;
    try std.testing.expectEqual(QuantFormat.mxfp8, attn_binding.format);
    try std.testing.expectEqual(TensorRole.attention, attn_binding.role);
    try std.testing.expectEqual(@as(usize, 32), attn_binding.scale_row_block);
    try std.testing.expectEqual(@as(usize, 2), attn_binding.scale_rows);
    try std.testing.expectEqual(@as(usize, 2), attn_binding.scale_cols);
    try std.testing.expectEqual(@as(usize, 3), src.denseCount());

    var attn_m = try src.decodeBinding(attn_binding, allocator);
    defer attn_m.deinit();
    try std.testing.expectEqual(@as(usize, 64 * 64), attn_m.data.len);
    const expected_dense_head = [_]f32{ 1.0, 2.0, -1.0, 0.5, 1.5, 3.0, 1.75, 448.0 };
    for (expected_dense_head, 0..) |expected, i| try approx(attn_m.data[i], expected);
    try approx(attn_m.data[32], 4.0); // 2.0 * scale 2^1
    try approx(attn_m.data[32 * 64], 0.25); // 1.0 * scale 2^-2

    var ev = try src.expert(0, 0);
    try std.testing.expect(ev.bindingIndex(.w1) != null);
    var w1 = try ev.decode(.w1, allocator);
    defer w1.deinit();
    try std.testing.expectEqual(@as(usize, 32), w1.rows);
    try std.testing.expectEqual(@as(usize, 32), w1.cols);
    const expected_e2m1 = [_]f32{
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    for (0..32) |i| {
        const expected = expected_e2m1[i % 16];
        try approx(w1.data[i], expected);
    }
    try approx(w1.data[32], 0.25);
    try approx(w1.data[33], 0.5);
    try approx(w1.data[32 + 31], 0.5);

    var w2 = try ev.decode(.w2, allocator);
    defer w2.deinit();
    try approx(w2.data[0], 0.5);
    try approx(w2.data[1], 1.0);
    var w3 = try ev.decode(.w3, allocator);
    defer w3.deinit();
    try std.testing.expectEqual(@as(usize, 32 * 32), w3.data.len);
    try approx(w3.data[0], 0.5);

    const shared_binding = src.bindingForWeight("layers.0.ffn.shared_experts.w1.weight").?;
    try std.testing.expectEqual(QuantFormat.mxfp8, shared_binding.format);
    try std.testing.expectEqual(TensorRole.shared_expert, shared_binding.role);
    try std.testing.expectEqual(@as(usize, 32), shared_binding.scale_row_block);
    var shared_m = try src.decodeBinding(shared_binding, allocator);
    defer shared_m.deinit();
    try std.testing.expectEqual(@as(usize, 32 * 32), shared_m.data.len);
    try approx(shared_m.data[0], 2.0);
    try approx(shared_m.data[32 * 32 - 1], 2.0);

    const router_binding = src.bindingForWeight("layers.0.ffn.gate.weight").?;
    try std.testing.expectEqual(QuantFormat.bf16, router_binding.format);
    try std.testing.expectEqual(TensorRole.router, router_binding.role);
    var router_m = try src.decodeBinding(router_binding, allocator);
    defer router_m.deinit();
    try std.testing.expectEqual(@as(usize, 64), router_m.data.len);
    try approx(router_m.data[0], 1.0);
    try approx(router_m.data[1], -2.5);
    try approx(router_m.data[2], 0.25);
    try approx(router_m.data[3], 0.0);

    try std.testing.expect(src.readStats().payload_reads > 0);
    try std.testing.expect(src.readStats().payload_bytes_read > 0);
}

test "40 layers x 384 experts are enumerable without reading tensor payloads" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var name_arena = std.heap.ArenaAllocator.init(allocator);
    defer name_arena.deinit();
    const na = name_arena.allocator();

    const w_data: [16]u8 = @splat(0x21);
    const s_data = [_]u8{127};
    const shape_w = [_]usize{ 1, 16 };
    const shape_s = [_]usize{ 1, 1 };

    const projections = [_][]const u8{ "w1", "w2", "w3" };

    var index_entries: std.ArrayList(TestIndexEntry) = .empty;
    const shard_count: usize = 4;
    for (0..shard_count) |shard_idx| {
        const shard_name = try std.fmt.allocPrint(na, "model-{d:0>5}-of-00004.safetensors", .{shard_idx + 1});
        var tensors: std.ArrayList(TestTensor) = .empty;
        defer tensors.deinit(allocator);
        const layer_start = shard_idx * 10;
        for (layer_start..layer_start + 10) |layer| {
            for (0..384) |expert| {
                for (projections) |proj| {
                    const weight_name = try std.fmt.allocPrint(na, "layers.{d}.ffn.experts.{d}.{s}.weight", .{ layer, expert, proj });
                    const scale_name = try std.fmt.allocPrint(na, "layers.{d}.ffn.experts.{d}.{s}.scale", .{ layer, expert, proj });
                    try tensors.append(allocator, .{ .name = weight_name, .dtype = "I8", .shape = &shape_w, .data = &w_data });
                    try tensors.append(allocator, .{ .name = scale_name, .dtype = "U8", .shape = &shape_s, .data = &s_data });
                    try index_entries.append(na, .{ .name = weight_name, .shard = shard_name });
                    try index_entries.append(na, .{ .name = scale_name, .shard = shard_name });
                }
            }
        }
        try writeShardFile(tmp.dir, io, allocator, shard_name, tensors.items);
    }
    try writeIndexFile(tmp.dir, io, allocator, index_entries.items);

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);

    var src = try Source.open(allocator, io, dir_path);
    defer src.deinit();

    try std.testing.expectEqual(@as(usize, 40 * 384 * 6), src.tensorCount());
    try std.testing.expectEqual(@as(usize, 40), src.layerCount());
    try std.testing.expectEqual(@as(usize, 0), src.readStats().payload_bytes_read);
    try std.testing.expectEqual(@as(usize, 0), src.readStats().payload_reads);
    try std.testing.expectEqual(@as(usize, shard_count), src.readStats().shard_headers_parsed);

    for (0..40) |layer| {
        try std.testing.expectEqual(layer, src.layerIdAt(layer));
        try std.testing.expectEqual(@as(usize, 384), try src.expertCount(layer));
        const info = src.layerInfo(layer).?;
        try std.testing.expectEqual(@as(usize, 384), info.expertCount());
        try std.testing.expectEqual(@as(usize, 0), info.experts[0].expert);
        try std.testing.expectEqual(@as(usize, 383), info.experts[383].expert);
        var it = try src.iterateExperts(layer);
        var count: usize = 0;
        while (it.next()) |ev| : (count += 1) {
            try std.testing.expect(ev.entry.w1_binding != null);
            try std.testing.expect(ev.entry.w2_binding != null);
            try std.testing.expect(ev.entry.w3_binding != null);
        }
        try std.testing.expectEqual(@as(usize, 384), count);
    }
    try std.testing.expectEqual(@as(usize, 0), src.readStats().payload_bytes_read);

    var last = try src.expert(39, 383);
    var w1 = try last.decode(.w1, allocator);
    defer w1.deinit();
    try std.testing.expectEqual(@as(usize, 32), w1.data.len);
    try approx(w1.data[0], 0.5);
    try approx(w1.data[1], 1.0);
    // Only the single expert's packed weight (16 bytes) and scale (1 byte) were read.
    try std.testing.expectEqual(@as(usize, 17), src.readStats().payload_bytes_read);
    try std.testing.expectEqual(@as(usize, 2), src.readStats().payload_reads);
}

test "missing and duplicate scale tensors fail explicitly" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const w_data: [16]u8 = @splat(0x21);
    const s_data = [_]u8{127};
    const shape_w = [_]usize{ 1, 16 };
    const shape_s = [_]usize{ 1, 1 };

    // Missing MXFP4 expert scale tensor.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeShardFile(tmp.dir, io, allocator, "model.safetensors", &.{
            .{ .name = "layers.0.ffn.experts.0.w1.weight", .dtype = "I8", .shape = &shape_w, .data = &w_data },
        });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
        defer allocator.free(dir_path);
        try std.testing.expectError(error.MissingScalePair, Source.open(allocator, io, dir_path));
    }

    // Missing dense MXFP8 scale tensor.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dense_w: [32 * 32]u8 = @splat(0x38);
        const shape_dense = [_]usize{ 32, 32 };
        try writeShardFile(tmp.dir, io, allocator, "model.safetensors", &.{
            .{ .name = "layers.0.attn.wq_a.weight", .dtype = "F8_E4M3", .shape = &shape_dense, .data = &dense_w },
        });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
        defer allocator.free(dir_path);
        try std.testing.expectError(error.MissingScalePair, Source.open(allocator, io, dir_path));
    }

    // Missing NVFP4 amax/outer-scale pair.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const nv_w: [8]u8 = @splat(0x21); // E=1, rows=1, cols=16 -> packed cols=8
        const nv_s = [_]u8{0x38}; // one 16-column block
        const shape_nv_w = [_]usize{ 1, 1, 8 };
        const shape_nv_s = [_]usize{ 1, 1, 1 };
        try writeShardFile(tmp.dir, io, allocator, "model.safetensors", &.{
            .{ .name = "model.llm.layers.0.mlp.experts.w2_weight", .dtype = "U8", .shape = &shape_nv_w, .data = &nv_w },
            .{ .name = "model.llm.layers.0.mlp.experts.w2_weight_scale", .dtype = "F8_E4M3", .shape = &shape_nv_s, .data = &nv_s },
        });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
        defer allocator.free(dir_path);
        try std.testing.expectError(error.MissingScalePair, Source.open(allocator, io, dir_path));
    }

    // Duplicate scale candidates for one weight (`.scale` and `.weight_scale`).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeShardFile(tmp.dir, io, allocator, "model.safetensors", &.{
            .{ .name = "layers.0.ffn.experts.0.w1.weight", .dtype = "I8", .shape = &shape_w, .data = &w_data },
            .{ .name = "layers.0.ffn.experts.0.w1.scale", .dtype = "U8", .shape = &shape_s, .data = &s_data },
            .{ .name = "layers.0.ffn.experts.0.w1.weight_scale", .dtype = "U8", .shape = &shape_s, .data = &s_data },
        });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
        defer allocator.free(dir_path);
        try std.testing.expectError(error.DuplicateScalePair, Source.open(allocator, io, dir_path));
    }

    // Exact duplicate tensor key in the shard index is rejected by the JSON parser.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const bad_index = "{\"weight_map\":{\"layers.0.ffn.experts.0.w1.scale\":\"a.safetensors\",\"layers.0.ffn.experts.0.w1.scale\":\"a.safetensors\"}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = bad_index });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
        defer allocator.free(dir_path);
        try std.testing.expectError(error.DuplicateTensor, Source.open(allocator, io, dir_path));
    }
}

test "Inkling-style stacked NVFP4 and MXFP8 experts pair amax and de-interleave w13" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Layer 0 NVFP4: E=2, I=16, H=32.
    const e_count = 2;
    const inter = 16;
    const hidden = 32;
    var nv_w13_data = try allocator.alloc(u8, e_count * (2 * inter) * (hidden / 2));
    defer allocator.free(nv_w13_data);
    for (0..e_count) |e| {
        for (0..2 * inter) |r| {
            const pattern: u8 = if (r % 2 == 0) 0x21 else 0x43;
            const row_start = (e * (2 * inter) + r) * (hidden / 2);
            @memset(nv_w13_data[row_start .. row_start + hidden / 2], pattern);
        }
    }
    var nv_w13_scale = try allocator.alloc(u8, e_count * (2 * inter) * (hidden / NVFP4_BLOCK));
    defer allocator.free(nv_w13_scale);
    for (0..e_count) |e| {
        for (0..2 * inter) |r| {
            const base = (e * (2 * inter) + r) * (hidden / NVFP4_BLOCK);
            nv_w13_scale[base] = 0x38; // 1.0
            nv_w13_scale[base + 1] = 0x40; // 2.0
        }
    }
    const nv_amax = [_]f32{ 2688.0, 1344.0 };
    var nv_amax_bytes: [2 * 4]u8 = undefined;
    for (nv_amax, 0..) |v, i| writeF32Le(&nv_amax_bytes, i, v);
    var nv_denom_bytes: [4]u8 = undefined;
    writeF32Le(&nv_denom_bytes, 0, 2688.0);

    const nv_w2_data: [e_count * hidden * (inter / 2)]u8 = @splat(0x21);
    const nv_w2_scale: [e_count * hidden * (inter / NVFP4_BLOCK)]u8 = @splat(0x38);
    const shape_nv_w13 = [_]usize{ e_count, 2 * inter, hidden / 2 };
    const shape_nv_w13_scale = [_]usize{ e_count, 2 * inter, hidden / NVFP4_BLOCK };
    const shape_nv_w2 = [_]usize{ e_count, hidden, inter / 2 };
    const shape_nv_w2_scale = [_]usize{ e_count, hidden, inter / NVFP4_BLOCK };
    const shape_amax = [_]usize{e_count};
    const shape_denom = [_]usize{1};

    // Layer 1 MXFP8: E=2, I=32, H=32 (K=H=32 and down K=I=32, one block each).
    const inter1 = 32;
    var mx_w13_data = try allocator.alloc(u8, e_count * (2 * inter1) * hidden);
    defer allocator.free(mx_w13_data);
    for (0..e_count) |e| {
        for (0..2 * inter1) |r| {
            const code: u8 = if (r % 2 == 0) 0x38 else 0x40; // 1.0 / 2.0
            const row_start = (e * (2 * inter1) + r) * hidden;
            @memset(mx_w13_data[row_start .. row_start + hidden], code);
        }
    }
    var mx_w13_scale = try allocator.alloc(u8, e_count * (2 * inter1) * (hidden / MXFP8_BLOCK));
    defer allocator.free(mx_w13_scale);
    for (0..e_count) |e| {
        for (0..2 * inter1) |r| {
            mx_w13_scale[(e * (2 * inter1) + r) * (hidden / MXFP8_BLOCK)] = if (e == 0) 127 else 128;
        }
    }
    const mx_w2_data: [e_count * hidden * inter1]u8 = @splat(0x30); // 0.5
    var mx_w2_scale = try allocator.alloc(u8, e_count * hidden * (inter1 / MXFP8_BLOCK));
    defer allocator.free(mx_w2_scale);
    for (0..e_count) |e| {
        for (0..hidden) |r| mx_w2_scale[(e * hidden + r) * (inter1 / MXFP8_BLOCK)] = if (e == 0) 127 else 128;
    }
    const shape_mx_w13 = [_]usize{ e_count, 2 * inter1, hidden };
    const shape_mx_w13_scale = [_]usize{ e_count, 2 * inter1, hidden / MXFP8_BLOCK };
    const shape_mx_w2 = [_]usize{ e_count, hidden, inter1 };
    const shape_mx_w2_scale = [_]usize{ e_count, hidden, inter1 / MXFP8_BLOCK };

    // Dense Inkling attention and router (BF16, no scales).
    const dense_shape = [_]usize{ 2, 32 };
    var attn_bytes: [2 * 32 * 2]u8 = @splat(0);
    writeBf16Le(&attn_bytes, 0, 1.0);
    writeBf16Le(&attn_bytes, 32, 2.0);
    var router_bytes: [2 * 32 * 2]u8 = @splat(0);
    writeBf16Le(&router_bytes, 0, -2.0);

    try writeShardFile(tmp.dir, io, allocator, "model.safetensors", &.{
        .{ .name = "model.llm.layers.0.mlp.experts.w13_weight", .dtype = "U8", .shape = &shape_nv_w13, .data = nv_w13_data },
        .{ .name = "model.llm.layers.0.mlp.experts.w13_weight_scale", .dtype = "F8_E4M3", .shape = &shape_nv_w13_scale, .data = nv_w13_scale },
        .{ .name = "model.llm.layers.0.mlp.experts.w13_weight_amax", .dtype = "F32", .shape = &shape_amax, .data = &nv_amax_bytes },
        .{ .name = "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator", .dtype = "F32", .shape = &shape_denom, .data = &nv_denom_bytes },
        .{ .name = "model.llm.layers.0.mlp.experts.w2_weight", .dtype = "U8", .shape = &shape_nv_w2, .data = &nv_w2_data },
        .{ .name = "model.llm.layers.0.mlp.experts.w2_weight_scale", .dtype = "F8_E4M3", .shape = &shape_nv_w2_scale, .data = &nv_w2_scale },
        .{ .name = "model.llm.layers.0.mlp.experts.w2_weight_amax", .dtype = "F32", .shape = &shape_amax, .data = &nv_amax_bytes },
        .{ .name = "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator", .dtype = "F32", .shape = &shape_denom, .data = &nv_denom_bytes },
        .{ .name = "model.llm.layers.1.mlp.experts.w13_weight", .dtype = "F8_E4M3", .shape = &shape_mx_w13, .data = mx_w13_data },
        .{ .name = "model.llm.layers.1.mlp.experts.w13_weight_scale", .dtype = "U8", .shape = &shape_mx_w13_scale, .data = mx_w13_scale },
        .{ .name = "model.llm.layers.1.mlp.experts.w2_weight", .dtype = "F8_E4M3", .shape = &shape_mx_w2, .data = &mx_w2_data },
        .{ .name = "model.llm.layers.1.mlp.experts.w2_weight_scale", .dtype = "U8", .shape = &shape_mx_w2_scale, .data = mx_w2_scale },
        .{ .name = "model.llm.layers.0.attn.wq_du.weight", .dtype = "BF16", .shape = &dense_shape, .data = &attn_bytes },
        .{ .name = "model.llm.layers.0.mlp.gate.weight", .dtype = "BF16", .shape = &dense_shape, .data = &router_bytes },
    });

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);

    var src = try Source.open(allocator, io, dir_path);
    defer src.deinit();

    try std.testing.expectEqual(ModelFamily.inkling, src.family());
    try std.testing.expectEqual(@as(usize, 2), src.layerCount());
    try std.testing.expectEqual(@as(usize, 2), try src.expertCount(0));
    try std.testing.expectEqual(@as(usize, 2), try src.expertCount(1));

    const nv_info = src.tensorInfo("model.llm.layers.0.mlp.experts.w13_weight").?;
    try std.testing.expectEqual(TensorRole.routed_expert, nv_info.role);
    try std.testing.expectEqual(Projection.w13, nv_info.projection);
    try std.testing.expectEqual(TensorPart.amax, src.tensorInfo("model.llm.layers.0.mlp.experts.w13_weight_amax").?.part);
    try std.testing.expectEqual(TensorPart.denominator, src.tensorInfo("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator").?.part);

    const nv_binding = src.bindingForWeight("model.llm.layers.0.mlp.experts.w13_weight").?;
    try std.testing.expectEqual(QuantFormat.nvfp4, nv_binding.format);
    try std.testing.expect(nv_binding.stacked);
    try std.testing.expectEqual(@as(usize, 2), nv_binding.num_experts);
    try std.testing.expectEqual(@as(usize, 32), nv_binding.rows);
    try std.testing.expectEqual(@as(usize, 32), nv_binding.cols);
    try std.testing.expectEqual(NVFP4_BLOCK, nv_binding.scale_col_block);
    try std.testing.expect(nv_binding.amax_name != null);
    try std.testing.expect(nv_binding.denominator_name != null);
    try std.testing.expect(nv_binding.interleaved_w13);
    try std.testing.expectEqual(TensorRole.routed_expert, nv_binding.role);

    const mx_binding = src.bindingForWeight("model.llm.layers.1.mlp.experts.w13_weight").?;
    try std.testing.expectEqual(QuantFormat.mxfp8, mx_binding.format);
    try std.testing.expect(mx_binding.stacked);
    try std.testing.expectEqual(@as(usize, 64), mx_binding.rows);
    try std.testing.expectEqual(@as(usize, 64), mx_binding.scale_rows);
    try std.testing.expectEqual(@as(usize, 1), mx_binding.scale_cols);

    try std.testing.expectEqual(@as(usize, 2), src.denseCount());
    var saw_attention = false;
    var saw_router = false;
    for (0..src.denseCount()) |i| {
        const b = src.denseBinding(i);
        if (b.role == .attention) {
            saw_attention = true;
            try std.testing.expectEqual(QuantFormat.bf16, b.format);
            var m = try src.decodeBinding(b, allocator);
            defer m.deinit();
            try approx(m.data[0], 1.0);
            try approx(m.data[32], 2.0);
        } else if (b.role == .router) {
            saw_router = true;
            var m = try src.decodeBinding(b, allocator);
            defer m.deinit();
            try approx(m.data[0], -2.0);
        }
    }
    try std.testing.expect(saw_attention and saw_router);

    // NVFP4: expert 0 global = 2688/2688 = 1.0; expert 1 = 1344/2688 = 0.5.
    var nv_e0 = try src.expert(0, 0);
    var gate0 = try nv_e0.decode(.w1, allocator);
    defer gate0.deinit();
    try std.testing.expectEqual(@as(usize, 16), gate0.rows);
    try std.testing.expectEqual(@as(usize, 32), gate0.cols);
    try approx(gate0.data[0], 0.5);
    try approx(gate0.data[1], 1.0);
    try approx(gate0.data[15], 1.0);
    try approx(gate0.data[16], 1.0);
    try approx(gate0.data[17], 2.0);
    try approx(gate0.data[31], 2.0);
    var up0 = try nv_e0.decode(.w3, allocator);
    defer up0.deinit();
    try std.testing.expectEqual(@as(usize, 16), up0.rows);
    try approx(up0.data[0], 1.5);
    try approx(up0.data[1], 2.0);
    try approx(up0.data[16], 3.0);
    try approx(up0.data[17], 4.0);
    var w13_0 = try nv_e0.decode(.w13, allocator);
    defer w13_0.deinit();
    try std.testing.expectEqual(@as(usize, 32), w13_0.rows);
    try approx(w13_0.data[0], 0.5); // row 0 is gate
    try approx(w13_0.data[32], 1.5); // row 1 is up

    var nv_e1 = try src.expert(0, 1);
    var gate1 = try nv_e1.decode(.w1, allocator);
    defer gate1.deinit();
    try approx(gate1.data[0], 0.25);
    try approx(gate1.data[1], 0.5);
    try approx(gate1.data[16], 0.5);
    try approx(gate1.data[17], 1.0);
    var down1 = try nv_e1.decode(.w2, allocator);
    defer down1.deinit();
    try std.testing.expectEqual(@as(usize, 32), down1.rows);
    try std.testing.expectEqual(@as(usize, 16), down1.cols);
    try approx(down1.data[0], 0.25);
    try approx(down1.data[1], 0.5);

    // MXFP8 layer 1, expert 1 has scale 2^1 = 2.0.
    var mx_e1 = try src.expert(1, 1);
    var mx_gate = try mx_e1.decode(.w1, allocator);
    defer mx_gate.deinit();
    try std.testing.expectEqual(@as(usize, 32), mx_gate.rows);
    try std.testing.expectEqual(@as(usize, 32), mx_gate.cols);
    try approx(mx_gate.data[0], 2.0);
    try approx(mx_gate.data[31], 2.0);
    var mx_up = try mx_e1.decode(.w3, allocator);
    defer mx_up.deinit();
    try approx(mx_up.data[0], 4.0);
    var mx_down = try mx_e1.decode(.w2, allocator);
    defer mx_down.deinit();
    try std.testing.expectEqual(@as(usize, 32), mx_down.rows);
    try std.testing.expectEqual(@as(usize, 32), mx_down.cols);
    try approx(mx_down.data[0], 1.0);
}
