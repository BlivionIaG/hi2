// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Pure-Zig port of `hi2` run configuration, planning, workspace policy,
//! durable job state, and checkpoint tensor loading.
//!
//! Ported semantics:
//!   - `hi2/pipeline.py` config defaults, `check_inputs`, execution-mode
//!     resolution, calibration materialization, plan and run orchestration.
//!   - `hi2/runtime.py` atomic artifacts, exclusive locks, run manifests,
//!     ownership preflight, and `RunSession`.
//!   - `hi2/workspace.py` operator roots, persistent kind-scoped IDs,
//!     recipe capability checks, private cache/work allocation and managed
//!     state.
//!   - `hi2/jobs.py` durable submission, idempotency, resource leases,
//!     bounded events, cancellation, receipts and reconciliation.
//!   - `hi2/job_worker.py` ownership checks, dispatch receipt handling,
//!     exit publication and in-process supervision.
//!   - `hi2/model_loader.py` dtype resolution, safetensors tensor loading,
//!     key renaming, sharded/mmap embedding views and module materialization.
//!
//! Codec selection only resolves the normative code-plan ladder to code IDs;
//! codec math, tile encoding and row-table generation live in the shared
//! quantizer modules.

const std = @import("std");
const builtin = @import("builtin");
const codecs_extra = @import("codecs_extra.zig");
const hi4 = @import("hi4.zig");
const hi4_calib = @import("hi4_calib.zig");
const hi4_act_qad = @import("hi4_act_qad.zig");
const qad_model = @import("qad_lfm3_model.zig");
const qad_run = @import("qad_run.zig");
const qad_eval = @import("qad_eval.zig");
const lfm3_feed = @import("lfm3_activation_feed");
const sw = @import("safetensors_write");
const sf_shards = @import("safetensors_shards");
const dsv = @import("dsv_source");
const mx_decode = @import("mx_source_decode");

pub const engram_source = @import("engram_source.zig");
pub const engram_quant = @import("engram_quant.zig");
pub const EngramSourceView = engram_source.EngramSource;

pub const SCHEMA_VERSION: u32 = 1;

pub const FORMAT_VERSION_V5: []const u8 = "5.0";
pub const FORMAT_VERSION_V60: []const u8 = "6.0";
pub const FORMAT_VERSION_V61: []const u8 = "6.1";
pub const FORMAT_VERSION_V62: []const u8 = "6.2";
pub const FORMAT_VERSION_V63: []const u8 = "6.3";
pub const FORMAT_VERSION_HI4: []const u8 = "hi4";

pub const DEFAULT_CALIB_SEQS: i64 = 256;
pub const DEFAULT_SEQ_LEN: i64 = 2048;
pub const DEFAULT_CALIB_TOKENS: i64 = DEFAULT_CALIB_SEQS * DEFAULT_SEQ_LEN;
pub const MIN_CALIB_TOKENS_DENSE: i64 = 65_536;
pub const MIN_CALIB_TOKENS_MOE: i64 = 131_072;
pub const MIN_QAD_CALIB_TOKENS_DENSE: i64 = 262_144;
pub const MIN_QAD_CALIB_TOKENS_MOE: i64 = 524_288;

pub const MAX_EVENTS: usize = 1000;
pub const MAX_EVENT_BYTES: usize = 8192;
pub const MAX_STATUS_EVENTS: usize = 100;
pub const HEARTBEAT_STALE: f64 = 5.0;
pub const POLL_INTERVAL: f64 = 0.2;
pub const INTERRUPT_GRACE: f64 = 2.0;
pub const TERMINATE_GRACE: f64 = 2.0;

pub const DEFAULT_EXCLUDE: []const u8 =
    "(embed|lm_head|norm|\\.mlp\\.gate(\\.weight)?$|router|indexer|conv1d" ++
    "|\\.in_proj_[ab](\\.weight)?$|hyper_connection|\\.ple\\.(key_proj|value_proj|conv1d)" ++
    "|shared_expert_gate|(^|\\.)visual\\.|(^|\\.)mtp\\." ++
    "|ngram_embedding\\.shard_\\d+" ++
    "|engram_layer\\.multi_head_embedding|(^|\\.)vit\\.|(^|\\.)vision_tower\\.|(^|\\.)dfly_layers\\." ++
    "|hc_(attn|mlp)_layer|(attn|ffn)_hc|hc_head|\\.bias$)";

pub const DEFAULT_ROW_TABLE_INCLUDE: []const u8 =
    "(?:^|\\.)(?:embed_tokens\\.weight" ++
    "|ngram_embedding\\.shard_\\d+\\.weight" ++
    "|engram_layer\\.multi_head_embedding(?:\\.[^.]+)*\\.weight" ++
    "|lookup_table\\.weight|engram_table\\.weight)$";

const HARD_EXCLUDE_V5: []const u8 = "(^|\\.)(mtp|visual|vit|vision_tower|dfly_layers)\\.";
const HARD_EXCLUDE_V6: []const u8 =
    "(norm|\\.mlp\\.gate(\\.weight)?$|router|indexer|conv1d" ++
    "|\\.in_proj_[ab](\\.weight)?$|hyper_connection|\\.ple\\.(key_proj|value_proj|conv1d)" ++
    "|shared_expert_gate|(^|\\.)(visual|mtp|vit|vision_tower|dfly_layers)\\." ++
    "|ngram_embedding\\.shard_\\d+|engram_layer\\.multi_head_embedding" ++
    "|hc_(attn|mlp)_layer|(attn|ffn)_hc|hc_head|\\.bias$)";

const MODEL_IDENTITY: []const u8 = "sha256-content-v1";

pub const TERMINAL_STATES = [_][]const u8{ "succeeded", "failed", "cancelled", "interrupted" };

pub fn isTerminalState(state: []const u8) bool {
    for (TERMINAL_STATES) |s| {
        if (std.mem.eql(u8, s, state)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Owned JSON value with Python-compatible canonical serialization
// ---------------------------------------------------------------------------

pub const JsonObject = std.StringArrayHashMapUnmanaged(JsonValue);

pub const JsonValue = union(enum) {
    null,
    boolean: bool,
    integer: i64,
    float: f64,
    string: []const u8,
    array: []JsonValue,
    object: JsonObject,

    pub fn deinit(self: *JsonValue, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .null, .boolean, .integer, .float => {},
            .string => |s| allocator.free(s),
            .array => |arr| {
                for (arr) |*item| item.deinit(allocator);
                allocator.free(arr);
            },
            .object => |*obj| {
                var it = obj.iterator();
                while (it.next()) |entry| {
                    allocator.free(entry.key_ptr.*);
                    entry.value_ptr.deinit(allocator);
                }
                obj.deinit(allocator);
            },
        }
        self.* = .null;
    }

    pub fn get(self: *const JsonValue, key: []const u8) ?*const JsonValue {
        return switch (self.*) {
            .object => |*obj| obj.getPtr(key),
            else => null,
        };
    }

    pub fn getPtr(self: *JsonValue, key: []const u8) ?*JsonValue {
        return switch (self.*) {
            .object => |*obj| obj.getPtr(key),
            else => null,
        };
    }

    pub fn getObject(self: *const JsonValue, key: []const u8) ?*const JsonValue {
        const v = self.get(key) orelse return null;
        return switch (v.*) {
            .object => v,
            else => null,
        };
    }

    pub fn getString(self: *const JsonValue, key: []const u8) ?[]const u8 {
        const v = self.get(key) orelse return null;
        return switch (v.*) {
            .string => |s| s,
            else => null,
        };
    }

    pub fn getInteger(self: *const JsonValue, key: []const u8) ?i64 {
        const v = self.get(key) orelse return null;
        return switch (v.*) {
            .integer => |i| i,
            else => null,
        };
    }

    pub fn getBool(self: *const JsonValue, key: []const u8) ?bool {
        const v = self.get(key) orelse return null;
        return switch (v.*) {
            .boolean => |b| b,
            else => null,
        };
    }

    pub fn getFloat(self: *const JsonValue, key: []const u8) ?f64 {
        const v = self.get(key) orelse return null;
        return switch (v.*) {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => null,
        };
    }

    pub fn getArray(self: *const JsonValue, key: []const u8) ?[]const JsonValue {
        const v = self.get(key) orelse return null;
        return switch (v.*) {
            .array => |a| a,
            else => null,
        };
    }

    pub fn asString(self: *const JsonValue) ?[]const u8 {
        return switch (self.*) {
            .string => |s| s,
            else => null,
        };
    }

    pub fn asInteger(self: *const JsonValue) ?i64 {
        return switch (self.*) {
            .integer => |i| i,
            else => null,
        };
    }

    pub fn asFloat(self: *const JsonValue) ?f64 {
        return switch (self.*) {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => null,
        };
    }

    pub fn asBool(self: *const JsonValue) ?bool {
        return switch (self.*) {
            .boolean => |b| b,
            else => null,
        };
    }

    pub fn asArray(self: *const JsonValue) ?[]const JsonValue {
        return switch (self.*) {
            .array => |a| a,
            else => null,
        };
    }

    pub fn isNull(self: *const JsonValue) bool {
        return self.* == .null;
    }
};

pub fn jsonString(allocator: std.mem.Allocator, s: []const u8) !JsonValue {
    return .{ .string = try allocator.dupe(u8, s) };
}

pub fn jsonObjectPut(allocator: std.mem.Allocator, obj: *JsonObject, key: []const u8, value: JsonValue) !void {
    if (obj.getPtr(key)) |existing| {
        existing.deinit(allocator);
        existing.* = value;
        return;
    }
    const k = try allocator.dupe(u8, key);
    errdefer allocator.free(k);
    obj.put(allocator, k, value) catch |err| {
        var v = value;
        v.deinit(allocator);
        return err;
    };
}

pub fn jsonObjectPutString(allocator: std.mem.Allocator, obj: *JsonObject, key: []const u8, s: []const u8) !void {
    const sv = jsonString(allocator, s) catch |err| return err;
    try jsonObjectPut(allocator, obj, key, sv);
}

pub fn jsonObjectPutOptionalString(allocator: std.mem.Allocator, obj: *JsonObject, key: []const u8, s: ?[]const u8) !void {
    if (s) |v| {
        try jsonObjectPutString(allocator, obj, key, v);
    } else {
        try jsonObjectPut(allocator, obj, key, .null);
    }
}

fn fromStdJson(allocator: std.mem.Allocator, value: std.json.Value) !JsonValue {
    switch (value) {
        .null => return .null,
        .bool => |b| return .{ .boolean = b },
        .integer => |i| return .{ .integer = i },
        .float => |f| {
            if (!std.math.isFinite(f)) return error.NonFiniteJson;
            return .{ .float = f };
        },
        .number_string => |s| {
            if (std.fmt.parseInt(i64, s, 10)) |i| {
                return .{ .integer = i };
            } else |_| {}
            const f = std.fmt.parseFloat(f64, s) catch return error.InvalidJsonNumber;
            if (!std.math.isFinite(f)) return error.NonFiniteJson;
            return .{ .float = f };
        },
        .string => |s| return .{ .string = try allocator.dupe(u8, s) },
        .array => |arr| {
            const out = try allocator.alloc(JsonValue, arr.items.len);
            var filled: usize = 0;
            errdefer {
                for (out[0..filled]) |*item| item.deinit(allocator);
                allocator.free(out);
            }
            for (arr.items) |item| {
                out[filled] = try fromStdJson(allocator, item);
                filled += 1;
            }
            return .{ .array = out };
        },
        .object => |obj| {
            var out = JsonObject.empty;
            errdefer {
                var it = out.iterator();
                while (it.next()) |entry| {
                    allocator.free(entry.key_ptr.*);
                    entry.value_ptr.deinit(allocator);
                }
                out.deinit(allocator);
            }
            var it = obj.iterator();
            while (it.next()) |entry| {
                const key = try allocator.dupe(u8, entry.key_ptr.*);
                errdefer allocator.free(key);
                var child = try fromStdJson(allocator, entry.value_ptr.*);
                errdefer child.deinit(allocator);
                try out.put(allocator, key, child);
            }
            return .{ .object = out };
        },
    }
}

pub fn parseJson(allocator: std.mem.Allocator, bytes: []const u8) !JsonValue {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{
        .duplicate_field_behavior = .@"error",
    });
    defer parsed.deinit();
    return fromStdJson(allocator, parsed.value);
}

pub fn readJsonFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, max_bytes: usize) !JsonValue {
    const bytes = try readFileAlloc(io, allocator, path, max_bytes);
    defer allocator.free(bytes);
    return parseJson(allocator, bytes);
}

fn writeByteRepeated(w: *std.Io.Writer, byte: u8, count: usize) !void {
    var buf: [16]u8 = undefined;
    @memset(&buf, byte);
    var left = count;
    while (left > 0) {
        const n = @min(left, buf.len);
        try w.writeAll(buf[0..n]);
        left -= n;
    }
}

fn writeHex4Lower(w: *std.Io.Writer, value: u16) !void {
    const digits = "0123456789abcdef";
    var buf: [4]u8 = undefined;
    buf[0] = digits[@intCast((value >> 12) & 0xF)];
    buf[1] = digits[@intCast((value >> 8) & 0xF)];
    buf[2] = digits[@intCast((value >> 4) & 0xF)];
    buf[3] = digits[@intCast(value & 0xF)];
    try w.writeAll(&buf);
}

fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    var i: usize = 0;
    while (i < s.len) {
        const b = s[i];
        if (b < 0x80) {
            switch (b) {
                '"' => try w.writeAll("\\\""),
                '\\' => try w.writeAll("\\\\"),
                0x08 => try w.writeAll("\\b"),
                0x0c => try w.writeAll("\\f"),
                '\n' => try w.writeAll("\\n"),
                '\r' => try w.writeAll("\\r"),
                '\t' => try w.writeAll("\\t"),
                else => {
                    if (b < 0x20) {
                        try w.writeAll("\\u00");
                        const digits = "0123456789abcdef";
                        try w.writeByte(digits[b >> 4]);
                        try w.writeByte(digits[b & 0xF]);
                    } else {
                        try w.writeByte(b);
                    }
                },
            }
            i += 1;
            continue;
        }
        const seq_len = std.unicode.utf8ByteSequenceLength(b) catch {
            try w.writeAll("\\ufffd");
            i += 1;
            continue;
        };
        if (i + seq_len > s.len) {
            try w.writeAll("\\ufffd");
            i += 1;
            continue;
        }
        const cp = std.unicode.utf8Decode(s[i .. i + seq_len]) catch {
            try w.writeAll("\\ufffd");
            i += 1;
            continue;
        };
        if (cp <= 0xFFFF) {
            try w.writeAll("\\u");
            try writeHex4Lower(w, @intCast(cp));
        } else {
            const v: u32 = cp - 0x10000;
            const hi: u16 = @intCast(0xD800 + (v >> 10));
            const lo: u16 = @intCast(0xDC00 + (v & 0x3FF));
            try w.writeAll("\\u");
            try writeHex4Lower(w, hi);
            try w.writeAll("\\u");
            try writeHex4Lower(w, lo);
        }
        i += seq_len;
    }
    try w.writeByte('"');
}

/// Format a float identically to Python 3 `repr(float)` for JSON output.
pub fn writePythonFloat(w: *std.Io.Writer, value: f64) !void {
    if (!std.math.isFinite(value)) return error.NonFiniteFloat;
    const bits: u64 = @bitCast(value);
    const negative = (bits >> 63) != 0;
    if (value == 0.0) {
        try w.writeAll(if (negative) "-0.0" else "0.0");
        return;
    }
    const abs_v = @abs(value);
    var buf: [128]u8 = undefined;
    const raw = std.fmt.bufPrint(&buf, "{e}", .{abs_v}) catch return error.FloatFormatFailed;
    const e_idx = std.mem.indexOfScalar(u8, raw, 'e') orelse return error.FloatFormatFailed;
    const mantissa = raw[0..e_idx];
    const exp = try std.fmt.parseInt(i32, raw[e_idx + 1 ..], 10);

    var digits_buf: [64]u8 = undefined;
    var dlen: usize = 0;
    for (mantissa) |ch| {
        if (ch == '.') continue;
        if (dlen >= digits_buf.len) return error.FloatFormatFailed;
        digits_buf[dlen] = ch;
        dlen += 1;
    }
    while (dlen > 1 and digits_buf[dlen - 1] == '0') dlen -= 1;
    const digits = digits_buf[0..dlen];

    if (negative) try w.writeByte('-');
    if (exp < -4 or exp >= 16) {
        try w.writeByte(digits[0]);
        if (digits.len > 1) {
            try w.writeByte('.');
            try w.writeAll(digits[1..]);
        }
        try w.writeByte('e');
        if (exp < 0) {
            try w.writeByte('-');
            const ae: u32 = @intCast(-exp);
            if (ae < 10) try w.writeByte('0');
            try w.print("{d}", .{ae});
        } else {
            try w.writeByte('+');
            const ae: u32 = @intCast(exp);
            if (ae < 10) try w.writeByte('0');
            try w.print("{d}", .{ae});
        }
        return;
    }
    if (exp >= 0) {
        const int_len: usize = @intCast(exp + 1);
        if (digits.len <= int_len) {
            try w.writeAll(digits);
            try writeByteRepeated(w, '0', int_len - digits.len);
            try w.writeAll(".0");
        } else {
            try w.writeAll(digits[0..int_len]);
            try w.writeByte('.');
            try w.writeAll(digits[int_len..]);
        }
    } else {
        const zeros: usize = @intCast(-exp - 1);
        try w.writeAll("0.");
        try writeByteRepeated(w, '0', zeros);
        try w.writeAll(digits);
    }
}

fn keysLessThan(_: void, lhs: []const u8, rhs: []const u8) bool {
    return std.mem.order(u8, lhs, rhs) == .lt;
}

fn writeJsonValue(w: *std.Io.Writer, value: *const JsonValue, pretty: bool, indent: usize) !void {
    switch (value.*) {
        .null => try w.writeAll("null"),
        .boolean => |b| try w.writeAll(if (b) "true" else "false"),
        .integer => |i| try w.print("{d}", .{i}),
        .float => |f| try writePythonFloat(w, f),
        .string => |s| try writeJsonString(w, s),
        .array => |arr| {
            if (arr.len == 0) {
                try w.writeAll("[]");
                return;
            }
            if (!pretty) {
                try w.writeByte('[');
                for (arr, 0..) |*item, idx| {
                    if (idx != 0) try w.writeByte(',');
                    try writeJsonValue(w, item, false, indent);
                }
                try w.writeByte(']');
                return;
            }
            try w.writeAll("[\n");
            for (arr, 0..) |*item, idx| {
                try writeByteRepeated(w, ' ', indent + 2);
                try writeJsonValue(w, item, true, indent + 2);
                if (idx + 1 != arr.len) try w.writeByte(',');
                try w.writeByte('\n');
            }
            try writeByteRepeated(w, ' ', indent);
            try w.writeByte(']');
        },
        .object => |*obj| {
            const count = obj.count();
            if (count == 0) {
                try w.writeAll("{}");
                return;
            }
            // Use a small stack buffer for common keys, avoiding allocation in
            // serializers called from locked state transitions.
            var stack_keys: [64][]const u8 = undefined;
            var keys_slice: [][]const u8 = undefined;
            var heap_keys: ?[][]const u8 = null;
            defer if (heap_keys) |hk| std.heap.page_allocator.free(hk);
            if (count <= stack_keys.len) {
                keys_slice = stack_keys[0..count];
            } else {
                heap_keys = try std.heap.page_allocator.alloc([]const u8, count);
                keys_slice = heap_keys.?;
            }
            var it = obj.iterator();
            var ki: usize = 0;
            while (it.next()) |entry| : (ki += 1) {
                keys_slice[ki] = entry.key_ptr.*;
            }
            std.mem.sort([]const u8, keys_slice, {}, keysLessThan);

            if (!pretty) {
                try w.writeByte('{');
                for (keys_slice, 0..) |key, idx| {
                    if (idx != 0) try w.writeByte(',');
                    try writeJsonString(w, key);
                    try w.writeByte(':');
                    const item = obj.getPtr(key).?;
                    try writeJsonValue(w, item, false, indent);
                }
                try w.writeByte('}');
                return;
            }
            try w.writeAll("{\n");
            for (keys_slice, 0..) |key, idx| {
                try writeByteRepeated(w, ' ', indent + 2);
                try writeJsonString(w, key);
                try w.writeAll(": ");
                const item = obj.getPtr(key).?;
                try writeJsonValue(w, item, true, indent + 2);
                if (idx + 1 != count) try w.writeByte(',');
                try w.writeByte('\n');
            }
            try writeByteRepeated(w, ' ', indent);
            try w.writeByte('}');
        },
    }
}

pub fn jsonToCompactAlloc(allocator: std.mem.Allocator, value: *const JsonValue) ![]u8 {
    var aw = std.Io.Writer.Allocating.init(allocator);
    errdefer aw.deinit();
    try writeJsonValue(&aw.writer, value, false, 0);
    return try aw.toOwnedSlice();
}

pub fn jsonToPrettyAlloc(allocator: std.mem.Allocator, value: *const JsonValue) ![]u8 {
    var aw = std.Io.Writer.Allocating.init(allocator);
    errdefer aw.deinit();
    try writeJsonValue(&aw.writer, value, true, 0);
    return try aw.toOwnedSlice();
}

pub fn cloneJson(allocator: std.mem.Allocator, value: *const JsonValue) !JsonValue {
    return switch (value.*) {
        .null => .null,
        .boolean => |b| .{ .boolean = b },
        .integer => |i| .{ .integer = i },
        .float => |f| .{ .float = f },
        .string => |s| .{ .string = try allocator.dupe(u8, s) },
        .array => |arr| blk: {
            const out = try allocator.alloc(JsonValue, arr.len);
            var filled: usize = 0;
            errdefer {
                for (out[0..filled]) |*item| item.deinit(allocator);
                allocator.free(out);
            }
            for (arr) |*item| {
                out[filled] = cloneJson(allocator, item) catch |err| return err;
                filled += 1;
            }
            break :blk .{ .array = out };
        },
        .object => |*obj| blk: {
            var out = JsonObject.empty;
            errdefer {
                var it = out.iterator();
                while (it.next()) |entry| {
                    allocator.free(entry.key_ptr.*);
                    entry.value_ptr.deinit(allocator);
                }
                out.deinit(allocator);
            }
            var it = obj.iterator();
            while (it.next()) |entry| {
                const key = try allocator.dupe(u8, entry.key_ptr.*);
                errdefer allocator.free(key);
                var child = try cloneJson(allocator, entry.value_ptr);
                errdefer child.deinit(allocator);
                try out.put(allocator, key, child);
            }
            break :blk .{ .object = out };
        },
    };
}

// ---------------------------------------------------------------------------
// Hashing, randomness, atomic files, locks
// ---------------------------------------------------------------------------

pub fn hexEncode(allocator: std.mem.Allocator, bytes: []const u8) ![]u8 {
    const out = try allocator.alloc(u8, bytes.len * 2);
    const digits = "0123456789abcdef";
    for (bytes, 0..) |b, i| {
        out[i * 2] = digits[b >> 4];
        out[i * 2 + 1] = digits[b & 0xF];
    }
    return out;
}

pub fn randomHex(allocator: std.mem.Allocator, io: std.Io, n_bytes: usize) ![]u8 {
    const raw = try allocator.alloc(u8, n_bytes);
    defer allocator.free(raw);
    io.random(raw);
    return hexEncode(allocator, raw);
}

pub fn sha256BytesHex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn objectDigestHex(allocator: std.mem.Allocator, value: *const JsonValue) ![64]u8 {
    const compact = try jsonToCompactAlloc(allocator, value);
    defer allocator.free(compact);
    return sha256BytesHex(compact);
}

pub fn objectDigestAlloc(allocator: std.mem.Allocator, value: *const JsonValue) ![]u8 {
    const hex = try objectDigestHex(allocator, value);
    return allocator.dupe(u8, &hex);
}

pub fn readFileAlloc(io: std.Io, allocator: std.mem.Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    if (std.fs.path.isAbsolute(path)) {
        return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_bytes));
    }
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_bytes));
}

fn openFileForRead(io: std.Io, path: []const u8) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) {
        return std.Io.Dir.openFileAbsolute(io, path, .{});
    }
    return std.Io.Dir.cwd().openFile(io, path, .{});
}

pub fn fileDigestHex(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![64]u8 {
    _ = allocator;
    var file = try openFileForRead(io, path);
    defer file.close(io);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [64 * 1024]u8 = undefined;
    var offset: u64 = 0;
    while (true) {
        const n = try file.readPositionalAll(io, &buf, offset);
        if (n == 0) break;
        hasher.update(buf[0..n]);
        offset += n;
        if (n < buf.len) break;
    }
    const digest = hasher.finalResult();
    return std.fmt.bytesToHex(digest, .lower);
}

fn ensureParentDir(io: std.Io, path: []const u8) !void {
    const parent = std.fs.path.dirname(path) orelse return;
    if (parent.len == 0) return;
    if (std.fs.path.isAbsolute(parent)) {
        try std.Io.Dir.cwd().createDirPath(io, parent);
    } else {
        try std.Io.Dir.cwd().createDirPath(io, parent);
    }
}

/// Commit a file atomically after its full contents have been flushed.
pub fn atomicWriteFile(io: std.Io, path: []const u8, bytes: []const u8) !void {
    try ensureParentDir(io, path);
    var af = try std.Io.Dir.cwd().createFileAtomic(io, path, .{
        .permissions = std.Io.File.Permissions.fromMode(0o600),
        .make_path = true,
        .replace = true,
    });
    defer af.deinit(io);
    try af.file.writeStreamingAll(io, bytes);
    try af.file.sync(io);
    try af.replace(io);
}

pub fn atomicWriteJson(allocator: std.mem.Allocator, io: std.Io, path: []const u8, value: *const JsonValue) !void {
    const pretty = try jsonToPrettyAlloc(allocator, value);
    defer allocator.free(pretty);
    var with_newline = try allocator.alloc(u8, pretty.len + 1);
    defer allocator.free(with_newline);
    @memcpy(with_newline[0..pretty.len], pretty);
    with_newline[pretty.len] = '\n';
    try atomicWriteFile(io, path, with_newline);
}

pub const LockBusy = error{ResourceBusy};

pub const LockGuard = struct {
    file: std.Io.File,
    io: std.Io,
    locked: bool,

    pub fn acquire(io: std.Io, path: []const u8) !LockGuard {
        try ensureParentDir(io, path);
        const file = if (std.fs.path.isAbsolute(path))
            try std.Io.Dir.createFileAbsolute(io, path, .{
                .read = true,
                .truncate = false,
                .permissions = std.Io.File.Permissions.fromMode(0o600),
            })
        else
            try std.Io.Dir.cwd().createFile(io, path, .{
                .read = true,
                .truncate = false,
                .permissions = std.Io.File.Permissions.fromMode(0o600),
            });
        errdefer file.close(io);
        const got = try file.tryLock(io, .exclusive);
        if (!got) return error.ResourceBusy;
        return .{ .file = file, .io = io, .locked = true };
    }

    pub fn acquireBlocking(io: std.Io, path: []const u8) !LockGuard {
        try ensureParentDir(io, path);
        const file = if (std.fs.path.isAbsolute(path))
            try std.Io.Dir.createFileAbsolute(io, path, .{
                .read = true,
                .truncate = false,
                .permissions = std.Io.File.Permissions.fromMode(0o600),
            })
        else
            try std.Io.Dir.cwd().createFile(io, path, .{
                .read = true,
                .truncate = false,
                .permissions = std.Io.File.Permissions.fromMode(0o600),
            });
        errdefer file.close(io);
        try file.lock(io, .exclusive);
        return .{ .file = file, .io = io, .locked = true };
    }

    pub fn release(self: *LockGuard) void {
        if (!self.locked) return;
        self.file.unlock(self.io);
        self.file.close(self.io);
        self.locked = false;
    }

    pub fn deinit(self: *LockGuard) void {
        self.release();
    }
};

pub fn exclusiveLock(io: std.Io, path: []const u8) !LockGuard {
    return LockGuard.acquire(io, path);
}

// ---------------------------------------------------------------------------
// Paths and filesystem metadata
// ---------------------------------------------------------------------------

pub fn dupeZ(allocator: std.mem.Allocator, s: []const u8) ![:0]u8 {
    const buf = try allocator.allocSentinel(u8, s.len, 0);
    @memcpy(buf, s);
    return buf;
}

pub fn hasPathTraversalComponent(path: []const u8) bool {
    var it = std.mem.tokenizeScalar(u8, path, '/');
    while (it.next()) |component| {
        if (std.mem.eql(u8, component, "..")) return true;
    }
    return false;
}

pub fn hasNul(path: []const u8) bool {
    return std.mem.indexOfScalar(u8, path, 0) != null;
}

fn realPathOptional(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !?[]u8 {
    const rp = std.Io.Dir.cwd().realPathFileAlloc(io, path, allocator) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return null,
        else => return err,
    };
    const out = try allocator.dupe(u8, rp);
    allocator.free(rp);
    return out;
}

/// Resolve a path like Python `Path.resolve(strict=...)`.
/// Existing paths resolve symlinks; missing paths resolve through their
/// longest existing ancestor while normalizing `.` and `..`.
pub fn resolvePathAlloc(allocator: std.mem.Allocator, io: std.Io, raw: []const u8, strict: bool) ![]u8 {
    if (raw.len == 0 or hasNul(raw)) return error.InvalidPath;
    if (try realPathOptional(allocator, io, raw)) |rp| return rp;
    if (strict) return error.FileNotFound;

    var abs: []u8 = undefined;
    if (std.fs.path.isAbsolute(raw)) {
        abs = try std.fs.path.resolveAlloc(allocator, &.{raw});
    } else {
        const cwd = try std.process.currentPathAlloc(io, allocator);
        defer allocator.free(cwd);
        abs = try std.fs.path.resolveAlloc(allocator, &.{ cwd, raw });
    }
    defer allocator.free(abs);

    if (try realPathOptional(allocator, io, abs)) |rp| return rp;

    var suffix = std.ArrayList([]const u8).empty;
    defer suffix.deinit(allocator);
    var probe: []const u8 = abs;
    while (true) {
        if (try realPathOptional(allocator, io, probe)) |real| {
            defer allocator.free(real);
            var out = std.ArrayList(u8).empty;
            errdefer out.deinit(allocator);
            try out.appendSlice(allocator, real);
            var idx = suffix.items.len;
            while (idx > 0) {
                idx -= 1;
                if (out.items.len == 0 or out.items[out.items.len - 1] != '/') {
                    try out.append(allocator, '/');
                }
                try out.appendSlice(allocator, suffix.items[idx]);
            }
            if (out.items.len == 0) try out.append(allocator, '/');
            return try out.toOwnedSlice(allocator);
        }
        const parent = std.fs.path.dirname(probe) orelse break;
        if (std.mem.eql(u8, parent, probe)) break;
        try suffix.append(allocator, std.fs.path.basename(probe));
        probe = parent;
    }
    return allocator.dupe(u8, abs);
}

pub fn pathIsRelativeTo(child: []const u8, parent: []const u8) bool {
    if (std.mem.eql(u8, child, parent)) return true;
    if (std.mem.eql(u8, parent, "/")) return std.fs.path.isAbsolute(child);
    if (child.len <= parent.len) return false;
    if (!std.mem.startsWith(u8, child, parent)) return false;
    return child[parent.len] == '/';
}

pub fn pathsOverlap(a: []const u8, b: []const u8) bool {
    return pathIsRelativeTo(a, b) or pathIsRelativeTo(b, a);
}

pub fn pathJoin(allocator: std.mem.Allocator, a: []const u8, b: []const u8) ![]u8 {
    if (a.len == 0) return allocator.dupe(u8, b);
    if (std.mem.eql(u8, a, "/")) return std.fmt.allocPrint(allocator, "/{s}", .{b});
    return std.fmt.allocPrint(allocator, "{s}/{s}", .{ a, b });
}

pub fn currentUid() u32 {
    return switch (builtin.os.tag) {
        .linux => if (builtin.link_libc) std.c.getuid() else std.os.linux.getuid(),
        else => std.c.getuid(),
    };
}

pub const PathKind = enum { file, dir, symlink, other };

pub const PathStat = struct {
    kind: PathKind,
    mode: u32,
    uid: u32,
    nlink: u32,
    dev: u64,
    ino: u64,
};

fn kindFromMode(mode: u32) PathKind {
    return switch (mode & 0o170000) {
        0o040000 => .dir,
        0o100000 => .file,
        0o120000 => .symlink,
        else => .other,
    };
}

/// lstat/stat using Linux statx or libc fstatat. Returns null if missing.
pub fn statPath(allocator: std.mem.Allocator, io: std.Io, path: []const u8, follow: bool) !?PathStat {
    _ = io;
    if (hasNul(path)) return error.InvalidPath;
    const pz = try dupeZ(allocator, path);
    defer allocator.free(pz);
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const flags: u32 = if (follow) 0 else std.os.linux.AT.SYMLINK_NOFOLLOW;
        const rc = std.os.linux.statx(
            std.os.linux.AT.FDCWD,
            pz.ptr,
            flags,
            .{ .MODE = true, .TYPE = true, .UID = true, .NLINK = true, .INO = true },
            &stx,
        );
        const err = std.os.linux.errno(rc);
        switch (err) {
            .SUCCESS => {
                const mode: u32 = stx.mode;
                return PathStat{
                    .kind = kindFromMode(mode),
                    .mode = mode,
                    .uid = stx.uid,
                    .nlink = stx.nlink,
                    .dev = (@as(u64, stx.dev_major) << 32) | stx.dev_minor,
                    .ino = stx.ino,
                };
            },
            .NOENT, .NOTDIR => return null,
            else => return error.StatFailed,
        }
    } else {
        var st: std.c.Stat = undefined;
        const flags: u32 = if (follow) 0 else @intCast(std.posix.AT.SYMLINK_NOFOLLOW);
        const rc = std.c.fstatat(std.posix.AT.FDCWD, pz.ptr, &st, flags);
        if (rc != 0) {
            const err = std.posix.errno(rc);
            switch (err) {
                .NOENT, .NOTDIR => return null,
                else => return error.StatFailed,
            }
        }
        const mode: u32 = @intCast(st.mode);
        return PathStat{
            .kind = kindFromMode(mode),
            .mode = mode,
            .uid = @intCast(st.uid),
            .nlink = @intCast(st.nlink),
            .dev = @intCast(@as(i64, st.dev)),
            .ino = @intCast(st.ino),
        };
    }
}

fn openFileAny(io: std.Io, path: []const u8, options: std.Io.Dir.OpenFileOptions) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return try std.Io.Dir.openFileAbsolute(io, path, options);
    return try std.Io.Dir.cwd().openFile(io, path, options);
}

pub fn pathExists(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !bool {
    return (try statPath(allocator, io, path, true)) != null;
}

pub fn pathIsFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !bool {
    const st = (try statPath(allocator, io, path, true)) orelse return false;
    return st.kind == .file;
}

pub fn pathIsDir(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !bool {
    const st = (try statPath(allocator, io, path, true)) orelse return false;
    return st.kind == .dir;
}

pub fn pathIsSymlink(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !bool {
    const st = (try statPath(allocator, io, path, false)) orelse return false;
    return st.kind == .symlink;
}

pub fn listDirAlloc(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![][]u8 {
    var dir = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.openDirAbsolute(io, path, .{ .iterate = true })
    else
        try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    var out = std.ArrayList([]u8).empty;
    errdefer {
        for (out.items) |name| allocator.free(name);
        out.deinit(allocator);
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        const name = try allocator.dupe(u8, entry.name);
        errdefer allocator.free(name);
        try out.append(allocator, name);
    }
    std.mem.sort([]u8, out.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    return out.toOwnedSlice(allocator);
}

pub fn freeNameList(allocator: std.mem.Allocator, names: [][]u8) void {
    for (names) |n| allocator.free(n);
    allocator.free(names);
}

fn dirIsEmpty(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !bool {
    const names = try listDirAlloc(allocator, io, path);
    defer freeNameList(allocator, names);
    return names.len == 0;
}

pub fn envGet(key: [:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(key.ptr) orelse return null;
    return std.mem.span(raw);
}

pub fn nowSeconds(io: std.Io) f64 {
    const ts = std.Io.Clock.real.now(io);
    return @as(f64, @floatFromInt(ts.nanoseconds)) / 1_000_000_000.0;
}

pub fn nowMonotonic(io: std.Io) f64 {
    const ts = std.Io.Clock.awake.now(io);
    return @as(f64, @floatFromInt(ts.nanoseconds)) / 1_000_000_000.0;
}

// ---------------------------------------------------------------------------
// Runtime: manifests, ownership, RunSession, environment
// ---------------------------------------------------------------------------

pub const RuntimeError = error{
    UnsupportedRunManifest,
    IncompatibleResume,
    UnownedWorkdir,
    UnownedOutput,
    InvalidWorkdir,
    RunBusy,
};

pub fn readRun(allocator: std.mem.Allocator, io: std.Io, workdir: []const u8) !JsonValue {
    const path = try pathJoin(allocator, workdir, "run.json");
    defer allocator.free(path);
    var record = readJsonFile(allocator, io, path, 64 * 1024 * 1024) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return error.UnsupportedRunManifest,
        else => return err,
    };
    const schema = record.getInteger("schema_version") orelse {
        record.deinit(allocator);
        return error.UnsupportedRunManifest;
    };
    const run_id = record.getString("run_id") orelse "";
    if (schema != SCHEMA_VERSION or run_id.len == 0) {
        record.deinit(allocator);
        return error.UnsupportedRunManifest;
    }
    return record;
}

pub fn buildEnvironment(allocator: std.mem.Allocator, io: std.Io, code_paths: []const []const u8) !JsonValue {
    var obj = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = obj };
        tmp.deinit(allocator);
    }
    try jsonObjectPutString(allocator, &obj, "platform", @tagName(builtin.os.tag));
    try jsonObjectPutString(allocator, &obj, "arch", @tagName(builtin.cpu.arch));
    try jsonObjectPut(allocator, &obj, "python", .null);
    try jsonObjectPut(allocator, &obj, "torch", .null);
    try jsonObjectPut(allocator, &obj, "transformers", .null);
    try jsonObjectPut(allocator, &obj, "safetensors", .null);
    if (code_paths.len == 0) {
        try jsonObjectPutString(allocator, &obj, "code_sha256", &sha256BytesHex(""));
    } else {
        var files = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = files };
            tmp.deinit(allocator);
        }
        // The caller provides already-sorted file paths.
        for (code_paths) |p| {
            const digest = try fileDigestHex(allocator, io, p);
            const base = std.fs.path.basename(p);
            const key = try allocator.dupe(u8, base);
            errdefer allocator.free(key);
            try files.put(allocator, key, .{ .string = try allocator.dupe(u8, &digest) });
        }
        var files_val = JsonValue{ .object = files };
        const digest = try objectDigestAlloc(allocator, &files_val);
        files_val.deinit(allocator);
        try jsonObjectPut(allocator, &obj, "code_sha256", .{ .string = digest });
    }
    return .{ .object = obj };
}

pub fn checkRunOwnership(
    allocator: std.mem.Allocator,
    io: std.Io,
    workdir: []const u8,
    outputs: []const []const u8,
    identity: *const JsonValue,
) !void {
    var run_id_cached: ?[64]u8 = null;
    // Ownership checks only compute the identity digest if a manifest/marker exists.
    const stat = try statPath(allocator, io, workdir, true);
    if (stat) |st| {
        if (st.kind != .dir) return error.InvalidWorkdir;
        const run_path = try pathJoin(allocator, workdir, "run.json");
        defer allocator.free(run_path);
        if (try pathExists(io, allocator, run_path)) {
            const hex = objectDigestHex(allocator, identity) catch |err| return err;
            run_id_cached = hex;
            var record = try readRun(allocator, io, workdir);
            defer record.deinit(allocator);
            const rid = record.getString("run_id") orelse return error.UnsupportedRunManifest;
            if (!std.mem.eql(u8, rid, &hex)) return error.IncompatibleResume;
        } else {
            const names = try listDirAlloc(allocator, io, workdir);
            defer freeNameList(allocator, names);
            for (names) |name| {
                if (!std.mem.eql(u8, name, ".run.lock")) return error.UnownedWorkdir;
            }
        }
    }
    for (outputs) |output| {
        const st = try statPath(allocator, io, output, true);
        if (st) |s| {
            const nonempty = s.kind != .dir or !(try dirIsEmpty(allocator, io, output));
            if (nonempty) {
                const marker = try pathJoin(allocator, output, ".hi2-owner.json");
                defer allocator.free(marker);
                if (!try pathIsFile(io, allocator, marker)) return error.UnownedOutput;
                const hex = run_id_cached orelse try objectDigestHex(allocator, identity);
                var marker_json = try readJsonFile(allocator, io, marker, 1024 * 1024);
                defer marker_json.deinit(allocator);
                const mid = marker_json.getString("run_id") orelse return error.IncompatibleResume;
                if (!std.mem.eql(u8, mid, &hex)) return error.IncompatibleResume;
            }
        }
    }
}

fn readJson(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !JsonValue {
    return readJsonFile(allocator, io, path, 64 * 1024 * 1024);
}

pub const PhaseEvent = struct {
    phase: []const u8,
    status: []const u8,
    details: ?JsonValue = null,
};

pub const RunSession = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    workdir: []const u8,
    outputs: []const []const u8,
    identity: JsonValue,
    run_id: [64]u8,
    attempt_id: [32]u8,
    record: JsonValue,
    previous: ?JsonValue,
    lock: ?LockGuard,
    output_locks: std.ArrayList(LockGuard),
    publication_backups: std.StringArrayHashMapUnmanaged(?[]u8),
    active: bool,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        workdir: []const u8,
        identity: *const JsonValue,
        outputs: []const []const u8,
    ) !RunSession {
        const run_id = try objectDigestHex(allocator, identity);
        const attempt_raw = try randomHex(allocator, io, 16);
        defer allocator.free(attempt_raw);
        var record = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = record };
            tmp.deinit(allocator);
        }
        try jsonObjectPut(allocator, &record, "schema_version", .{ .integer = SCHEMA_VERSION });
        try jsonObjectPutString(allocator, &record, "run_id", &run_id);
        var id_clone = try cloneJson(allocator, identity);
        defer id_clone.deinit(allocator);
        switch (id_clone) {
            .object => |*obj| {
                var it = obj.iterator();
                while (it.next()) |entry| {
                    const key = try allocator.dupe(u8, entry.key_ptr.*);
                    errdefer allocator.free(key);
                    var val = entry.value_ptr.*;
                    entry.value_ptr.* = .null;
                    errdefer val.deinit(allocator);
                    try record.put(allocator, key, val);
                }
            },
            else => {},
        }
        try jsonObjectPutString(allocator, &record, "attempt_id", attempt_raw);
        var outputs_val = try allocator.alloc(JsonValue, outputs.len);
        var filled: usize = 0;
        errdefer {
            for (outputs_val[0..filled]) |*v| v.deinit(allocator);
            allocator.free(outputs_val);
        }
        for (outputs) |out| {
            const resolved = try resolvePathAlloc(allocator, io, out, false);
            outputs_val[filled] = .{ .string = resolved };
            filled += 1;
        }
        try jsonObjectPut(allocator, &record, "outputs", .{ .array = outputs_val });
        try jsonObjectPutString(allocator, &record, "state", "running");
        const empty_phases = try allocator.alloc(JsonValue, 0);
        try jsonObjectPut(allocator, &record, "phases", .{ .array = empty_phases });

        var owned_outputs = try allocator.alloc([]const u8, outputs.len);
        var ofilled: usize = 0;
        errdefer {
            for (owned_outputs[0..ofilled]) |p| allocator.free(p);
            allocator.free(owned_outputs);
        }
        for (outputs) |out| {
            owned_outputs[ofilled] = try resolvePathAlloc(allocator, io, out, false);
            ofilled += 1;
        }
        const workdir_copy = try resolvePathAlloc(allocator, io, workdir, false);
        const id_clone2 = try cloneJson(allocator, identity);
        var attempt_id: [32]u8 = undefined;
        @memcpy(&attempt_id, attempt_raw[0..32]);
        return .{
            .allocator = allocator,
            .io = io,
            .workdir = workdir_copy,
            .outputs = owned_outputs,
            .identity = id_clone2,
            .run_id = run_id,
            .attempt_id = attempt_id,
            .record = .{ .object = record },
            .previous = null,
            .lock = null,
            .output_locks = std.ArrayList(LockGuard).empty,
            .publication_backups = .empty,
            .active = false,
        };
    }

    pub fn deinit(self: *RunSession) void {
        if (self.active) self.closeWithOutcome(null, null, false) catch {};
        var ol = self.output_locks;
        self.output_locks = std.ArrayList(LockGuard).empty;
        for (ol.items) |*g| g.release();
        ol.deinit(self.allocator);
        var it = self.publication_backups.iterator();
        while (it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            if (entry.value_ptr.*) |bytes| self.allocator.free(bytes);
        }
        self.publication_backups.deinit(self.allocator);
        if (self.previous) |*p| {
            var prev = p.*;
            prev.deinit(self.allocator);
        }
        self.record.deinit(self.allocator);
        self.identity.deinit(self.allocator);
        for (self.outputs) |p| self.allocator.free(p);
        self.allocator.free(self.outputs);
        self.allocator.free(self.workdir);
    }

    fn writeRecord(self: *RunSession) !void {
        const run_path = try pathJoin(self.allocator, self.workdir, "run.json");
        defer self.allocator.free(run_path);
        try atomicWriteJson(self.allocator, self.io, run_path, &self.record);
    }

    pub fn enter(self: *RunSession) !void {
        try std.Io.Dir.cwd().createDirPath(self.io, self.workdir);
        const run_lock_path = try pathJoin(self.allocator, self.workdir, ".run.lock");
        defer self.allocator.free(run_lock_path);
        var guard = LockGuard.acquire(self.io, run_lock_path) catch |err| switch (err) {
            error.ResourceBusy => return error.RunBusy,
            else => return err,
        };
        errdefer guard.release();
        const run_path = try pathJoin(self.allocator, self.workdir, "run.json");
        defer self.allocator.free(run_path);
        if (try pathExists(self.io, self.allocator, run_path)) {
            var old = try readRun(self.allocator, self.io, self.workdir);
            errdefer old.deinit(self.allocator);
            const old_id = old.getString("run_id") orelse return error.IncompatibleResume;
            if (!std.mem.eql(u8, old_id, &self.run_id)) {
                old.deinit(self.allocator);
                return error.IncompatibleResume;
            }
            self.previous = old;
            if (self.record.get("phases")) |_| {
                if (self.previous.?.get("phases")) |p| {
                    var cloned_phases = try cloneJson(self.allocator, p);
                    errdefer cloned_phases.deinit(self.allocator);
                    try jsonObjectPut(self.allocator, &self.record.object, "phases", cloned_phases);
                    cloned_phases = .null;
                }
            }
        } else {
            const names = try listDirAlloc(self.allocator, self.io, self.workdir);
            defer freeNameList(self.allocator, names);
            for (names) |name| {
                if (!std.mem.eql(u8, name, ".run.lock")) return error.UnownedWorkdir;
            }
        }
        // Acquire output locks in sorted canonical order.
        const OutputSort = struct {
            path: []const u8,
            idx: usize,
        };
        var sorted = try self.allocator.alloc(OutputSort, self.outputs.len);
        defer self.allocator.free(sorted);
        for (self.outputs, 0..) |p, i| sorted[i] = .{ .path = p, .idx = i };
        std.mem.sort(OutputSort, sorted, {}, struct {
            fn lt(_: void, a: OutputSort, b: OutputSort) bool {
                return std.mem.order(u8, a.path, b.path) == .lt;
            }
        }.lt);
        for (sorted) |item| {
            const resolved = try resolvePathAlloc(self.allocator, self.io, item.path, false);
            defer self.allocator.free(resolved);
            const digest = sha256BytesHex(resolved);
            const lock_name = try std.fmt.allocPrint(self.allocator, ".hi2-output-{s}.lock", .{digest[0..24]});
            defer self.allocator.free(lock_name);
            const parent = std.fs.path.dirname(resolved) orelse ".";
            const lock_path = try pathJoin(self.allocator, parent, lock_name);
            defer self.allocator.free(lock_path);
            var g = try LockGuard.acquire(self.io, lock_path);
            try self.output_locks.append(self.allocator, g);
            _ = &g;
            const owner_path = try pathJoin(self.allocator, resolved, ".hi2-owner.json");
            defer self.allocator.free(owner_path);
            const exists = try pathExists(self.io, self.allocator, resolved);
            if (exists) {
                const nonempty = !(try pathIsDir(self.io, self.allocator, resolved)) or !(try dirIsEmpty(self.allocator, self.io, resolved));
                if (nonempty) {
                    if (!try pathIsFile(self.io, self.allocator, owner_path)) return error.UnownedOutput;
                    var stored = try readJson(self.allocator, self.io, owner_path);
                    defer stored.deinit(self.allocator);
                    const stored_id = stored.getString("run_id") orelse return error.UnownedOutput;
                    if (!std.mem.eql(u8, stored_id, &self.run_id)) return error.UnownedOutput;
                }
            }
        }
        for (self.outputs) |output| {
            try std.Io.Dir.cwd().createDirPath(self.io, output);
            var marker_val = JsonValue{ .object = JsonObject.empty };
            defer marker_val.deinit(self.allocator);
            try jsonObjectPut(self.allocator, &marker_val.object, "schema_version", .{ .integer = SCHEMA_VERSION });
            try jsonObjectPutString(self.allocator, &marker_val.object, "run_id", &self.run_id);
            const work_resolved = try resolvePathAlloc(self.allocator, self.io, self.workdir, false);
            defer self.allocator.free(work_resolved);
            try jsonObjectPutString(self.allocator, &marker_val.object, "workdir", work_resolved);
            const owner_path = try pathJoin(self.allocator, output, ".hi2-owner.json");
            defer self.allocator.free(owner_path);
            try atomicWriteJson(self.allocator, self.io, owner_path, &marker_val);
        }
        const now = nowSeconds(self.io);
        try jsonObjectPut(self.allocator, &self.record.object, "started_at", .{ .float = now });
        try jsonObjectPut(self.allocator, &self.record.object, "updated_at", .{ .float = now });
        try self.writeRecord();
        self.lock = guard;
        self.active = true;
    }

    pub fn phase(self: *RunSession, phase_name: []const u8, status: []const u8, details: ?*const JsonObject) !void {
        var event = JsonObject.empty;
        defer {
            var ev = JsonValue{ .object = event };
            ev.deinit(self.allocator);
        }
        try jsonObjectPutString(self.allocator, &event, "phase", phase_name);
        try jsonObjectPutString(self.allocator, &event, "status", status);
        if (details) |d| {
            var it = d.iterator();
            while (it.next()) |entry| {
                var val = try cloneJson(self.allocator, entry.value_ptr);
                errdefer val.deinit(self.allocator);
                try jsonObjectPut(self.allocator, &event, entry.key_ptr.*, val);
            }
        }
        try self.appendPhaseEvent(&event);
        const run_path = try pathJoin(self.allocator, self.workdir, "run.json");
        defer self.allocator.free(run_path);
        try atomicWriteJson(self.allocator, self.io, run_path, &self.record);
    }

    fn appendPhaseEvent(self: *RunSession, event: *const JsonObject) !void {
        const phases = self.record.getPtr("phases") orelse return error.InvalidRunRecord;
        var arr: []JsonValue = undefined;
        switch (phases.*) {
            .array => |a| arr = a,
            else => return error.InvalidRunRecord,
        }
        const new_arr = try self.allocator.alloc(JsonValue, arr.len + 1);
        var copied: usize = 0;
        errdefer {
            for (new_arr[0..copied]) |*v| v.deinit(self.allocator);
            self.allocator.free(new_arr);
        }
        for (arr) |*item| {
            new_arr[copied] = try cloneJson(self.allocator, item);
            copied += 1;
        }
        var ev_val = JsonValue{ .object = (try cloneObject(self.allocator, event)) };
        new_arr[arr.len] = ev_val;
        ev_val = .null;
        // Truncate to the latest 256 phase events.
        const final_len = new_arr.len;
        var start: usize = 0;
        if (final_len > 256) {
            start = final_len - 256;
            for (new_arr[0..start]) |*old| old.deinit(self.allocator);
        }
        const kept = try self.allocator.alloc(JsonValue, final_len - start);
        @memcpy(kept, new_arr[start..]);
        self.allocator.free(new_arr);
        for (arr) |*item| item.deinit(self.allocator);
        self.allocator.free(arr);
        phases.* = .{ .array = kept };
        const count = self.record.getInteger("phase_event_count") orelse 0;
        try jsonObjectPut(self.allocator, &self.record.object, "phase_event_count", .{ .integer = count + 1 });
        try jsonObjectPut(self.allocator, &self.record.object, "updated_at", .{ .float = nowSeconds(self.io) });
    }

    pub fn complete(self: *RunSession, result: *const JsonValue) !void {
        try jsonObjectPutString(self.allocator, &self.record.object, "state", "succeeded");
        var result_clone = try cloneJson(self.allocator, result);
        errdefer result_clone.deinit(self.allocator);
        try jsonObjectPut(self.allocator, &self.record.object, "result", result_clone);
        result_clone = .null;
        try jsonObjectPut(self.allocator, &self.record.object, "updated_at", .{ .float = nowSeconds(self.io) });
        for (self.outputs) |output| {
            const marker = try pathJoin(self.allocator, output, "hi2_run.json");
            defer self.allocator.free(marker);
            const backup: ?[]u8 = if (try pathExists(self.io, self.allocator, marker))
                try readFileAlloc(self.io, self.allocator, marker, 64 * 1024 * 1024)
            else
                null;
            if (self.publication_backups.getPtr(marker)) |_| {
                // Same output path listed twice; keep first backup.
                if (backup) |b| self.allocator.free(b);
            } else {
                const key = try self.allocator.dupe(u8, marker);
                try self.publication_backups.put(self.allocator, key, backup);
            }
            try atomicWriteJson(self.allocator, self.io, marker, &self.record);
        }
        try self.writeRecord();
    }

    pub fn fail(self: *RunSession, error_type: []const u8, message: []const u8, interrupted: bool) !void {
        try self.closeWithOutcome(error_type, message, interrupted);
    }

    fn closeWithOutcome(self: *RunSession, error_type: ?[]const u8, message: ?[]const u8, interrupted: bool) !void {
        _ = interrupted;
        var it = self.publication_backups.iterator();
        while (it.next()) |entry| {
            const marker = entry.key_ptr.*;
            if (entry.value_ptr.*) |original| {
                try atomicWriteFile(self.io, marker, original);
            } else {
                std.Io.Dir.deleteFileAbsolute(self.io, marker) catch {};
            }
        }
        const state_str = if (error_type == null) "interrupted" else "failed";
        try jsonObjectPutString(self.allocator, &self.record.object, "state", state_str);
        if (error_type != null) {
            var err_val = JsonValue{ .object = JsonObject.empty };
            try jsonObjectPutString(self.allocator, &err_val.object, "type", error_type.?);
            try jsonObjectPutString(self.allocator, &err_val.object, "message", message orelse "");
            try jsonObjectPut(self.allocator, &self.record.object, "error", err_val);
        }
        try jsonObjectPut(self.allocator, &self.record.object, "updated_at", .{ .float = nowSeconds(self.io) });
        const run_path = try pathJoin(self.allocator, self.workdir, "run.json");
        defer self.allocator.free(run_path);
        try atomicWriteJson(self.allocator, self.io, run_path, &self.record);
        self.releaseLocks();
    }

    fn releaseLocks(self: *RunSession) void {
        for (self.output_locks.items) |*g| g.release();
        self.output_locks.clearRetainingCapacity();
        if (self.lock) |*g| {
            g.release();
            self.lock = null;
        }
        self.active = false;
    }

    pub fn close(self: *RunSession) void {
        self.releaseLocks();
    }
};

fn cloneObject(allocator: std.mem.Allocator, obj: *const JsonObject) !JsonObject {
    var out = JsonObject.empty;
    errdefer {
        var it = out.iterator();
        while (it.next()) |entry| {
            allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit(allocator);
        }
        out.deinit(allocator);
    }
    var it = obj.iterator();
    while (it.next()) |entry| {
        const key = try allocator.dupe(u8, entry.key_ptr.*);
        errdefer allocator.free(key);
        var child = try cloneJson(allocator, entry.value_ptr);
        errdefer child.deinit(allocator);
        try out.put(allocator, key, child);
    }
    return out;
}

test "json canonical compact and pretty sorting and python float repr" {
    const alloc = std.testing.allocator;
    var obj = JsonValue{ .object = JsonObject.empty };
    defer obj.deinit(alloc);
    try jsonObjectPut(alloc, &obj.object, "b", .{ .integer = 1 });
    try jsonObjectPut(alloc, &obj.object, "a", .{ .float = 3.5 });
    try jsonObjectPut(alloc, &obj.object, "c", .{ .float = 0.00005 });
    try jsonObjectPut(alloc, &obj.object, "s", .{ .string = try alloc.dupe(u8, "x/y\n\u{00e9}") });
    try jsonObjectPut(alloc, &obj.object, "z", .{ .float = 0.0 });
    try jsonObjectPut(alloc, &obj.object, "n", .null);
    try jsonObjectPut(alloc, &obj.object, "t", .{ .boolean = true });
    const compact = try jsonToCompactAlloc(alloc, &obj);
    defer alloc.free(compact);
    try std.testing.expectEqualStrings(
        "{\"a\":3.5,\"b\":1,\"c\":5e-05,\"n\":null,\"s\":\"x/y\\n\\u00e9\",\"t\":true,\"z\":0.0}",
        compact,
    );
    const digest = try objectDigestHex(alloc, &obj);
    try std.testing.expect(digest.len == 64);
}

test "atomic file and exclusive lock semantics" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const alloc = std.testing.allocator;
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const path = try std.fmt.allocPrint(alloc, "{s}/sub/out.json", .{root});
    defer alloc.free(path);
    var val = JsonValue{ .object = JsonObject.empty };
    defer val.deinit(alloc);
    try jsonObjectPut(alloc, &val.object, "k", .{ .integer = 7 });
    try atomicWriteJson(alloc, io, path, &val);
    var read = try readJsonFile(alloc, io, path, 1024);
    defer read.deinit(alloc);
    try std.testing.expectEqual(@as(?i64, 7), read.getInteger("k"));

    const lock_path = try std.fmt.allocPrint(alloc, "{s}/sub/.lock", .{root});
    defer alloc.free(lock_path);
    var guard = try exclusiveLock(io, lock_path);
    defer guard.deinit();
    try std.testing.expectError(error.ResourceBusy, exclusiveLock(io, lock_path));
}

test "run session lifecycle writes manifest and phases" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const alloc = std.testing.allocator;
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const work = try std.fmt.allocPrint(alloc, "{s}/work", .{root});
    defer alloc.free(work);
    const out = try std.fmt.allocPrint(alloc, "{s}/out", .{root});
    defer alloc.free(out);
    var identity = JsonValue{ .object = JsonObject.empty };
    defer identity.deinit(alloc);
    try jsonObjectPut(alloc, &identity.object, "recipe", .{ .integer = 1 });
    const outputs = [_][]const u8{out};
    var session = try RunSession.init(alloc, io, work, &identity, &outputs);
    try session.enter();
    try session.phase("preflight", "ok", null);
    var result = JsonValue{ .object = JsonObject.empty };
    defer result.deinit(alloc);
    try jsonObjectPut(alloc, &result.object, "quantized_layers", .{ .integer = 1 });
    try session.complete(&result);
    session.close();
    defer session.deinit();
    var manifest = try readRun(alloc, io, work);
    defer manifest.deinit(alloc);
    try std.testing.expectEqualStrings("succeeded", manifest.getString("state").?);
    const run_marker = try std.fmt.allocPrint(alloc, "{s}/hi2_run.json", .{out});
    defer alloc.free(run_marker);
    try std.testing.expect(try pathIsFile(io, alloc, run_marker));
}

// ---------------------------------------------------------------------------
// Python-compatible regular expression subset (used by checkpoint filters)
// ---------------------------------------------------------------------------

const MAX_REGEX_STATES = 1024;
const MAX_REGEX_DEPTH = 64;

const CharClass = struct {
    negate: bool = false,
    bits: [4]u64 = .{ 0, 0, 0, 0 },

    fn addChar(self: *CharClass, c: u8) void {
        self.bits[c >> 6] |= @as(u64, 1) << @intCast(c & 63);
    }

    fn addRange(self: *CharClass, lo: u8, hi: u8) void {
        var c: u16 = lo;
        while (c <= hi) : (c += 1) self.addChar(@intCast(c));
    }

    fn containsRaw(self: *const CharClass, c: u8) bool {
        return (self.bits[c >> 6] & (@as(u64, 1) << @intCast(c & 63))) != 0;
    }

    fn matches(self: *const CharClass, c: u8) bool {
        const present = self.containsRaw(c);
        return if (self.negate) !present else present;
    }

    fn addComplement(self: *CharClass, other: *const CharClass) void {
        var c: u32 = 0;
        while (c < 256) : (c += 1) {
            const byte: u8 = @intCast(c);
            if (!other.containsRaw(byte)) self.addChar(byte);
        }
    }
};

const AssertionKind = enum { start, end, word_boundary, not_word_boundary };

const RegexNode = union(enum) {
    empty,
    char: u8,
    any,
    class: CharClass,
    assertion: AssertionKind,
    concat: []*RegexNode,
    alt: []*RegexNode,
    repeat: struct { child: *RegexNode, min: u32, max: ?u32 },
    group: *RegexNode,
};

fn isRegexWord(c: u8) bool {
    return (c >= '0' and c <= '9') or (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

fn addDigitClass(cl: *CharClass) void {
    cl.addRange('0', '9');
}

fn addWordClass(cl: *CharClass) void {
    cl.addRange('0', '9');
    cl.addRange('A', 'Z');
    cl.addRange('a', 'z');
    cl.addChar('_');
}

fn addSpaceClass(cl: *CharClass) void {
    cl.addChar(' ');
    cl.addChar('\t');
    cl.addChar('\n');
    cl.addChar('\r');
    cl.addChar(0x0c);
    cl.addChar(0x0b);
}

fn isClassEscape(c: u8) bool {
    return c == 'd' or c == 'D' or c == 'w' or c == 'W' or c == 's' or c == 'S';
}

fn applyClassEscape(cl: *CharClass, c: u8) void {
    switch (c) {
        'd' => addDigitClass(cl),
        'w' => addWordClass(cl),
        's' => addSpaceClass(cl),
        'D' => {
            var tmp = CharClass{};
            addDigitClass(&tmp);
            cl.addComplement(&tmp);
        },
        'W' => {
            var tmp = CharClass{};
            addWordClass(&tmp);
            cl.addComplement(&tmp);
        },
        'S' => {
            var tmp = CharClass{};
            addSpaceClass(&tmp);
            cl.addComplement(&tmp);
        },
        else => {},
    }
}

fn hexVal(c: u8) ?u8 {
    if (c >= '0' and c <= '9') return c - '0';
    if (c >= 'a' and c <= 'f') return c - 'a' + 10;
    if (c >= 'A' and c <= 'F') return c - 'A' + 10;
    return null;
}

const RegexParser = struct {
    alloc: std.mem.Allocator,
    pattern: []const u8,
    pos: usize = 0,
    depth: u32 = 0,

    fn peek(self: *const RegexParser) ?u8 {
        if (self.pos >= self.pattern.len) return null;
        return self.pattern[self.pos];
    }

    fn node(self: *RegexParser, value: RegexNode) !*RegexNode {
        const n = try self.alloc.create(RegexNode);
        n.* = value;
        return n;
    }

    fn parseEscapeChar(self: *RegexParser) !struct { char: ?u8, class: ?CharClass } {
        if (self.pos >= self.pattern.len) return error.InvalidRegex;
        const c = self.pattern[self.pos];
        self.pos += 1;
        if (isClassEscape(c)) {
            var cl = CharClass{};
            applyClassEscape(&cl, c);
            return .{ .char = null, .class = cl };
        }
        switch (c) {
            'n' => return .{ .char = '\n', .class = null },
            'r' => return .{ .char = '\r', .class = null },
            't' => return .{ .char = '\t', .class = null },
            'f' => return .{ .char = 0x0c, .class = null },
            'v' => return .{ .char = 0x0b, .class = null },
            '0' => return .{ .char = 0, .class = null },
            'x' => {
                if (self.pos + 2 > self.pattern.len) return error.InvalidRegex;
                const hi = hexVal(self.pattern[self.pos]) orelse return error.InvalidRegex;
                const lo = hexVal(self.pattern[self.pos + 1]) orelse return error.InvalidRegex;
                self.pos += 2;
                return .{ .char = (hi << 4) | lo, .class = null };
            },
            else => {},
        }
        if ((c >= '0' and c <= '9') or (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_') {
            return error.InvalidRegex;
        }
        return .{ .char = c, .class = null };
    }

    fn parseClass(self: *RegexParser) !*RegexNode {
        self.pos += 1; // '['
        var cl = CharClass{};
        if (self.peek() == '^') {
            cl.negate = true;
            self.pos += 1;
        }
        var first = true;
        var pending_char: ?u8 = null;
        while (true) {
            const c = self.peek() orelse return error.InvalidRegex;
            if (c == ']' and !first) {
                self.pos += 1;
                break;
            }
            first = false;
            self.pos += 1;
            if (c == '\\') {
                const esc = try self.parseEscapeChar();
                if (esc.char) |ch| {
                    if (pending_char) |p| {
                        if (self.peek() == '-' and self.pos + 1 < self.pattern.len and self.pattern[self.pos + 1] != ']') {
                            self.pos += 1;
                            const end_ch = try self.parseClassEndpoint();
                            if (end_ch < p) return error.InvalidRegex;
                            cl.addRange(p, end_ch);
                            pending_char = null;
                        } else {
                            cl.addChar(p);
                            pending_char = ch;
                        }
                    } else {
                        pending_char = ch;
                    }
                } else {
                    if (pending_char) |p| {
                        cl.addChar(p);
                        pending_char = null;
                    }
                    applyClassEscape(&cl, c);
                }
                continue;
            }
            if (c == '-' and pending_char != null and self.peek() != null and self.peek() != ']') {
                const end_ch = try self.parseClassEndpoint();
                if (end_ch < pending_char.?) return error.InvalidRegex;
                cl.addRange(pending_char.?, end_ch);
                pending_char = null;
                continue;
            }
            if (pending_char) |p| {
                cl.addChar(p);
                pending_char = null;
            }
            pending_char = c;
        }
        if (pending_char) |p| cl.addChar(p);
        return try self.node(.{ .class = cl });
    }

    fn parseClassEndpoint(self: *RegexParser) !u8 {
        if (self.pos >= self.pattern.len) return error.InvalidRegex;
        const c = self.pattern[self.pos];
        self.pos += 1;
        if (c == '\\') {
            const esc = try self.parseEscapeChar();
            return esc.char orelse error.InvalidRegex;
        }
        return c;
    }

    fn tryParseQuantifier(self: *RegexParser) !?struct { min: u32, max: ?u32 } {
        const c = self.peek() orelse return null;
        switch (c) {
            '*' => {
                self.pos += 1;
                return .{ .min = 0, .max = null };
            },
            '+' => {
                self.pos += 1;
                return .{ .min = 1, .max = null };
            },
            '?' => {
                self.pos += 1;
                return .{ .min = 0, .max = 1 };
            },
            '{' => {
                var p = self.pos + 1;
                var min_val: u32 = 0;
                var digits: usize = 0;
                while (p < self.pattern.len and self.pattern[p] >= '0' and self.pattern[p] <= '9') : (p += 1) {
                    min_val = min_val * 10 + @as(u32, self.pattern[p] - '0');
                    digits += 1;
                    if (min_val > 100000) return null;
                }
                if (digits == 0) return null;
                if (p < self.pattern.len and self.pattern[p] == '}') {
                    self.pos = p + 1;
                    return .{ .min = min_val, .max = min_val };
                }
                if (p >= self.pattern.len or self.pattern[p] != ',') return null;
                p += 1;
                var max_val: ?u32 = null;
                var max_digits: usize = 0;
                while (p < self.pattern.len and self.pattern[p] >= '0' and self.pattern[p] <= '9') : (p += 1) {
                    max_val = (max_val orelse 0) * 10 + @as(u32, self.pattern[p] - '0');
                    max_digits += 1;
                    if ((max_val orelse 0) > 100000) return null;
                }
                if (p >= self.pattern.len or self.pattern[p] != '}') return null;
                if (max_val) |mx| {
                    if (mx < min_val) return error.InvalidRegex;
                }
                if (max_digits == 0) max_val = null;
                self.pos = p + 1;
                return .{ .min = min_val, .max = max_val };
            },
            else => return null,
        }
    }

    fn parseAtom(self: *RegexParser) anyerror!*RegexNode {
        const c = self.peek() orelse return error.InvalidRegex;
        switch (c) {
            '(' => {
                self.pos += 1;
                self.depth += 1;
                defer self.depth -= 1;
                if (self.depth > MAX_REGEX_DEPTH) return error.InvalidRegex;
                if (self.pos < self.pattern.len and self.pattern[self.pos] == '?') {
                    if (self.pos + 1 < self.pattern.len and self.pattern[self.pos + 1] == ':') {
                        self.pos += 2;
                    } else if (self.pos + 2 < self.pattern.len and self.pattern[self.pos + 1] == 'P' and self.pattern[self.pos + 2] == '<') {
                        self.pos += 3;
                        while (self.pos < self.pattern.len and self.pattern[self.pos] != '>') self.pos += 1;
                        if (self.pos >= self.pattern.len) return error.InvalidRegex;
                        self.pos += 1;
                    } else {
                        return error.InvalidRegex;
                    }
                } else if (self.pos < self.pattern.len and self.pattern[self.pos] == 'P' and self.pos + 1 < self.pattern.len and self.pattern[self.pos + 1] == '<') {
                    self.pos += 2;
                    while (self.pos < self.pattern.len and self.pattern[self.pos] != '>') self.pos += 1;
                    if (self.pos >= self.pattern.len) return error.InvalidRegex;
                    self.pos += 1;
                }
                const inner = try self.parseAlt();
                if (self.peek() != ')') return error.InvalidRegex;
                self.pos += 1;
                return try self.node(.{ .group = inner });
            },
            '[' => return try self.parseClass(),
            ']' => return error.InvalidRegex,
            ')' => return error.InvalidRegex,
            '|' => return error.InvalidRegex,
            '*' , '+', '?' => return error.InvalidRegex,
            '.' => {
                self.pos += 1;
                return try self.node(.any);
            },
            '^' => {
                self.pos += 1;
                return try self.node(.{ .assertion = .start });
            },
            '$' => {
                self.pos += 1;
                return try self.node(.{ .assertion = .end });
            },
            '\\' => {
                self.pos += 1;
                if (self.pos >= self.pattern.len) return error.InvalidRegex;
                const esc_c = self.pattern[self.pos];
                if (esc_c == 'b') {
                    self.pos += 1;
                    return try self.node(.{ .assertion = .word_boundary });
                }
                if (esc_c == 'B') {
                    self.pos += 1;
                    return try self.node(.{ .assertion = .not_word_boundary });
                }
                if (esc_c == 'A') {
                    self.pos += 1;
                    return try self.node(.{ .assertion = .start });
                }
                if (esc_c == 'Z') {
                    self.pos += 1;
                    return try self.node(.{ .assertion = .end });
                }
                const esc = try self.parseEscapeChar();
                if (esc.class) |cl| return try self.node(.{ .class = cl });
                return try self.node(.{ .char = esc.char.? });
            },
            else => {
                self.pos += 1;
                return try self.node(.{ .char = c });
            },
        }
    }

    fn parseRepeat(self: *RegexParser) anyerror!*RegexNode {
        var atom = try self.parseAtom();
        if (try self.tryParseQuantifier()) |q| {
            if (q.min > 256 or (q.max orelse 0) > 256) return error.RegexTooComplex;
            if (self.peek()) |c| {
                if (c == '*' or c == '+' or c == '?' or c == '{') return error.InvalidRegex;
            }
            // Optional lazy/possessive marker.
            if (self.peek() == '?' or self.peek() == '+') self.pos += 1;
            atom = try self.node(.{ .repeat = .{ .child = atom, .min = q.min, .max = q.max } });
        }
        return atom;
    }

    fn parseConcat(self: *RegexParser) anyerror!*RegexNode {
        var items = std.ArrayList(*RegexNode).empty;
        while (self.peek()) |c| {
            if (c == ')' or c == '|') break;
            try items.append(self.alloc, try self.parseRepeat());
        }
        if (items.items.len == 0) return try self.node(.empty);
        if (items.items.len == 1) return items.items[0];
        const slice = try self.alloc.dupe(*RegexNode, items.items);
        return try self.node(.{ .concat = slice });
    }

    fn parseAlt(self: *RegexParser) anyerror!*RegexNode {
        var items = std.ArrayList(*RegexNode).empty;
        try items.append(self.alloc, try self.parseConcat());
        while (self.peek() == '|') {
            self.pos += 1;
            try items.append(self.alloc, try self.parseConcat());
        }
        if (items.items.len == 1) return items.items[0];
        const slice = try self.alloc.dupe(*RegexNode, items.items);
        return try self.node(.{ .alt = slice });
    }
};

const RegexInst = union(enum) {
    char: struct { c: u8, next: usize = 0 },
    any: struct { next: usize = 0 },
    class: struct { cl: CharClass, next: usize = 0 },
    assertion: struct { kind: AssertionKind, next: usize = 0 },
    split: struct { a: usize = 0, b: usize = 0 },
    jmp: struct { target: usize = 0 },
    accept,
};

const RegexFrag = struct {
    start: usize,
    outs: []const usize,
};

const RegexCompiler = struct {
    alloc: std.mem.Allocator,
    program: std.ArrayList(RegexInst) = .empty,

    fn emit(self: *RegexCompiler, inst: RegexInst) !usize {
        if (self.program.items.len >= MAX_REGEX_STATES) return error.RegexTooComplex;
        const idx = self.program.items.len;
        try self.program.append(self.alloc, inst);
        return idx;
    }

    fn patch(self: *RegexCompiler, patch_code: usize, target: usize) void {
        const idx = patch_code >> 1;
        const field = patch_code & 1;
        switch (self.program.items[idx]) {
            .char => |*c| c.next = target,
            .any => |*a| a.next = target,
            .class => |*c| c.next = target,
            .assertion => |*a| a.next = target,
            .split => |*s| {
                if (field == 0) s.a = target else s.b = target;
            },
            .jmp => |*j| j.target = target,
            .accept => {},
        }
    }

    fn outElect(self: *RegexCompiler, out: usize) ![]const usize {
        const slice = try self.alloc.alloc(usize, 1);
        slice[0] = out;
        return slice;
    }

    fn combineOuts(self: *RegexCompiler, a: []const usize, b: []const usize) ![]const usize {
        const slice = try self.alloc.alloc(usize, a.len + b.len);
        @memcpy(slice[0..a.len], a);
        @memcpy(slice[a.len..], b);
        return slice;
    }

    fn emptyFrag(self: *RegexCompiler) !RegexFrag {
        const idx = try self.emit(.{ .jmp = .{} });
        return .{ .start = idx, .outs = try self.outElect(idx << 1) };
    }

    fn compileNode(self: *RegexCompiler, node: *const RegexNode) anyerror!RegexFrag {
        switch (node.*) {
            .empty => return try self.emptyFrag(),
            .char => |c| {
                const idx = try self.emit(.{ .char = .{ .c = c } });
                return .{ .start = idx, .outs = try self.outElect(idx << 1) };
            },
            .any => {
                const idx = try self.emit(.{ .any = .{} });
                return .{ .start = idx, .outs = try self.outElect(idx << 1) };
            },
            .class => |cl| {
                const idx = try self.emit(.{ .class = .{ .cl = cl } });
                return .{ .start = idx, .outs = try self.outElect(idx << 1) };
            },
            .assertion => |kind| {
                const idx = try self.emit(.{ .assertion = .{ .kind = kind } });
                return .{ .start = idx, .outs = try self.outElect(idx << 1) };
            },
            .group => |inner| return try self.compileNode(inner),
            .concat => |items| {
                if (items.len == 0) return try self.emptyFrag();
                var frag = try self.compileNode(items[0]);
                for (items[1..]) |item| {
                    const next = try self.compileNode(item);
                    for (frag.outs) |o| self.patch(o, next.start);
                    frag = .{ .start = frag.start, .outs = next.outs };
                }
                return frag;
            },
            .alt => |items| {
                if (items.len == 0) return try self.emptyFrag();
                var frag = try self.compileNode(items[0]);
                for (items[1..]) |item| {
                    const next = try self.compileNode(item);
                    const split_idx = try self.emit(.{ .split = .{ .a = frag.start, .b = next.start } });
                    const combined = try self.combineOuts(frag.outs, next.outs);
                    frag = .{ .start = split_idx, .outs = combined };
                }
                return frag;
            },
            .repeat => |rep| {
                var result: ?RegexFrag = null;
                var i: u32 = 0;
                while (i < rep.min) : (i += 1) {
                    const piece = try self.compileNode(rep.child);
                    if (result) |*frag| {
                        for (frag.outs) |o| self.patch(o, piece.start);
                        frag.outs = piece.outs;
                    } else result = piece;
                }
                if (rep.max) |mx| {
                    var extra: u32 = rep.min;
                    while (extra < mx) : (extra += 1) {
                        const child = try self.compileNode(rep.child);
                        const split_idx = try self.emit(.{ .split = .{ .a = child.start } });
                        const piece = RegexFrag{ .start = split_idx, .outs = try self.combineOuts(child.outs, try self.outElect((split_idx << 1) | 1)) };
                        if (result) |*frag| {
                            for (frag.outs) |o| self.patch(o, piece.start);
                            frag.outs = piece.outs;
                        } else result = piece;
                    }
                } else {
                    // Unbounded tail: a* (min 0) or one more loop after min copies.
                    const child = try self.compileNode(rep.child);
                    const split_idx = try self.emit(.{ .split = .{ .a = child.start } });
                    for (child.outs) |o| self.patch(o, split_idx);
                    const star = RegexFrag{ .start = split_idx, .outs = try self.outElect((split_idx << 1) | 1) };
                    if (result) |*frag| {
                        for (frag.outs) |o| self.patch(o, star.start);
                        frag.outs = star.outs;
                    } else result = star;
                }
                return result orelse try self.emptyFrag();
            },
        }
    }
};

pub const Regex = struct {
    arena: std.heap.ArenaAllocator,
    program: []RegexInst,
    start: usize,
    accept: usize,

    pub fn compile(parent: std.mem.Allocator, pattern: []const u8) !Regex {
        var arena = std.heap.ArenaAllocator.init(parent);
        errdefer arena.deinit();
        const alloc = arena.allocator();
        var parser = RegexParser{ .alloc = alloc, .pattern = pattern };
        const root = try parser.parseAlt();
        if (parser.pos != pattern.len) return error.InvalidRegex;
        var compiler = RegexCompiler{ .alloc = alloc };
        const frag = try compiler.compileNode(root);
        const accept_idx = try compiler.emit(.accept);
        for (frag.outs) |o| compiler.patch(o, accept_idx);
        const program = try alloc.dupe(RegexInst, compiler.program.items);
        return .{ .arena = arena, .program = program, .start = frag.start, .accept = accept_idx };
    }

    pub fn deinit(self: *Regex) void {
        self.arena.deinit();
        self.* = undefined;
    }

    fn assertionOk(kind: AssertionKind, text: []const u8, pos: usize) bool {
        return switch (kind) {
            .start => pos == 0,
            .end => pos == text.len,
            .word_boundary => blk: {
                const prev = pos > 0 and isRegexWord(text[pos - 1]);
                const next = pos < text.len and isRegexWord(text[pos]);
                break :blk prev != next;
            },
            .not_word_boundary => blk: {
                const prev = pos > 0 and isRegexWord(text[pos - 1]);
                const next = pos < text.len and isRegexWord(text[pos]);
                break :blk prev == next;
            },
        };
    }

    fn addState(program: []const RegexInst, states: *[MAX_REGEX_STATES]bool, pc: usize, pos: usize, text: []const u8) void {
        var stack: [MAX_REGEX_STATES]usize = undefined;
        var sp: usize = 0;
        if (states[pc]) return;
        states[pc] = true;
        stack[sp] = pc;
        sp += 1;
        while (sp > 0) {
            sp -= 1;
            const p = stack[sp];
            switch (program[p]) {
                .split => |s| {
                    if (!states[s.a]) {
                        states[s.a] = true;
                        stack[sp] = s.a;
                        sp += 1;
                    }
                    if (!states[s.b]) {
                        states[s.b] = true;
                        stack[sp] = s.b;
                        sp += 1;
                    }
                },
                .jmp => |j| {
                    if (!states[j.target]) {
                        states[j.target] = true;
                        stack[sp] = j.target;
                        sp += 1;
                    }
                },
                .assertion => |a| {
                    if (Regex.assertionOk(a.kind, text, pos) and !states[a.next]) {
                        states[a.next] = true;
                        stack[sp] = a.next;
                        sp += 1;
                    }
                },
                else => {},
            }
        }
    }

    pub fn search(self: *const Regex, text: []const u8) bool {
        var cur: [MAX_REGEX_STATES]bool = undefined;
        var next: [MAX_REGEX_STATES]bool = undefined;
        @memset(cur[0..self.program.len], false);
        addState(self.program, &cur, self.start, 0, text);
        var cur_ptr: *[MAX_REGEX_STATES]bool = &cur;
        var next_ptr: *[MAX_REGEX_STATES]bool = &next;
        var pos: usize = 0;
        while (true) {
            if (cur_ptr[self.accept]) return true;
            if (pos >= text.len) return false;
            @memset(next_ptr[0..self.program.len], false);
            const byte = text[pos];
            for (self.program, 0..) |inst, idx| {
                if (!cur_ptr[idx]) continue;
                switch (inst) {
                    .char => |c| {
                        if (c.c == byte) addState(self.program, next_ptr, c.next, pos + 1, text);
                    },
                    .any => |a| {
                        if (byte != '\n') addState(self.program, next_ptr, a.next, pos + 1, text);
                    },
                    .class => |cl| {
                        if (cl.cl.matches(byte)) addState(self.program, next_ptr, cl.next, pos + 1, text);
                    },
                    else => {},
                }
            }
            const tmp = cur_ptr;
            cur_ptr = next_ptr;
            next_ptr = tmp;
            pos += 1;
        }
    }
};

/// Text-only preset exclusion pattern: engram/ngram tables, MTP/draft heads,
/// vision/audio encoders and other non-text tensors. Matches whole dotted
/// segments (or component prefixes) so companion scales/biases are also
/// excluded.
pub const TEXT_ONLY_EXCLUDE: []const u8 =
    "(^|\\.)(engram|ngram|mtp|vision|vision_tower|visual|vit|aligner|audio|speech|dfly_layers|dflash|dspark|depthformer|liquid_codec|draft|nextn|vl|projector|multimodal)(\\.|_|$)" ++
    "|(^|\\.)image_" ++
    "|(^|\\.)(mm_projector|multi_modal_projector)" ++
    "|ngram_embedding|multi_head_embedding|lookup_table|engram_table|engram_embeddings";

fn dropFilterCallback(ctx: ?*const anyopaque, name: []const u8) bool {
    const self: *const DropFilter = @ptrCast(@alignCast(ctx.?));
    return self.excludes(name);
}

/// Compiled tensor-name exclusion filter used by both source readers and
/// output/config builders. The text-only preset can be combined with a custom
/// `--exclude-tensors` regex; either match drops a tensor.
pub const DropFilter = struct {
    allocator: std.mem.Allocator,
    text_only: bool = false,
    custom_pattern: ?[]const u8 = null,
    preset_re: ?Regex = null,
    custom_re: ?Regex = null,

    fn compileSearchRegex(allocator: std.mem.Allocator, pattern: []const u8) !Regex {
        const wrapped = try std.fmt.allocPrint(allocator, "^.*(?:{s})", .{pattern});
        defer allocator.free(wrapped);
        return Regex.compile(allocator, wrapped) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidRegex,
        };
    }

    pub fn compile(
        allocator: std.mem.Allocator,
        text_only: bool,
        custom_pattern: ?[]const u8,
    ) !DropFilter {
        var self = DropFilter{
            .allocator = allocator,
            .text_only = text_only,
            .custom_pattern = custom_pattern,
        };
        errdefer self.deinit();
        if (custom_pattern) |pat| {
            if (pat.len == 0) return error.InvalidRegex;
            self.custom_re = try compileSearchRegex(allocator, pat);
        }
        if (text_only) {
            self.preset_re = try compileSearchRegex(allocator, TEXT_ONLY_EXCLUDE);
        }
        return self;
    }

    pub fn deinit(self: *DropFilter) void {
        if (self.preset_re) |*r| r.deinit();
        if (self.custom_re) |*r| r.deinit();
        self.* = undefined;
    }

    pub fn active(self: *const DropFilter) bool {
        return self.text_only or self.custom_re != null;
    }

    pub fn excludes(self: *const DropFilter, name: []const u8) bool {
        if (self.preset_re) |*r| {
            if (r.search(name)) return true;
        }
        if (self.custom_re) |*r| {
            if (r.search(name)) return true;
        }
        return false;
    }

    pub fn nameFilter(self: *const DropFilter) sf_shards.NameFilter {
        return .{
            .ctx = @ptrCast(self),
            .is_excluded = &dropFilterCallback,
        };
    }

    pub fn effectivePatternAlloc(self: *const DropFilter, allocator: std.mem.Allocator) !?[]u8 {
        if (self.text_only) {
            if (self.custom_pattern) |custom| {
                return try std.fmt.allocPrint(allocator, "(?:{s})|(?:{s})", .{ TEXT_ONLY_EXCLUDE, custom });
            }
            return try allocator.dupe(u8, TEXT_ONLY_EXCLUDE);
        }
        if (self.custom_pattern) |custom| return try allocator.dupe(u8, custom);
        return null;
    }
};

pub fn dropFilterExcludes(ctx: ?*const anyopaque, name: []const u8) bool {
    return dropFilterCallback(ctx, name);
}

test "regex engine handles anchors classes alternation and invalid syntax" {
    var r1 = try Regex.compile(std.testing.allocator, "^(?:model\\.layers\\.\\d+\\.|lm_head\\.weight$)");
    defer r1.deinit();
    try std.testing.expect(r1.search("model.layers.0.self_attn.q_proj.weight"));
    try std.testing.expect(r1.search("lm_head.weight"));
    try std.testing.expect(!r1.search("model.embed_tokens.weight"));

    var r2 = try Regex.compile(std.testing.allocator, "^.*\\.(?:gate|up|down)_proj\\.weight$");
    defer r2.deinit();
    try std.testing.expect(r2.search("model.layers.3.mlp.experts.0.up_proj.weight"));
    try std.testing.expect(!r2.search("model.layers.3.mlp.experts.0.gate_proj.bias"));

    var r3 = try Regex.compile(std.testing.allocator, "^(?:ab){2,3}$");
    defer r3.deinit();
    try std.testing.expect(r3.search("abab"));
    try std.testing.expect(r3.search("ababab"));
    try std.testing.expect(!r3.search("abababab"));

    try std.testing.expectError(error.InvalidRegex, Regex.compile(std.testing.allocator, "(abc"));
    try std.testing.expectError(error.InvalidRegex, Regex.compile(std.testing.allocator, "[z-a]"));
    try std.testing.expectError(error.InvalidRegex, Regex.compile(std.testing.allocator, "\\q"));
}

// ---------------------------------------------------------------------------
// Checkpoint-native dtypes, safetensors loading, and module materialization
// ---------------------------------------------------------------------------

pub const DType = enum {
    f64,
    f32,
    f16,
    bf16,
    f8_e4m3,
    f8_e5m2,
    f8_e8m0,
    i64,
    i32,
    i16,
    i8,
    u64,
    u32,
    u16,
    u8,
    bool_,

    pub fn fromName(text: []const u8) !DType {
        if (std.mem.eql(u8, text, "F64")) return .f64;
        if (std.mem.eql(u8, text, "F32")) return .f32;
        if (std.mem.eql(u8, text, "F16")) return .f16;
        if (std.mem.eql(u8, text, "BF16")) return .bf16;
        if (std.mem.eql(u8, text, "F8_E4M3") or
            std.mem.eql(u8, text, "F8_E4M3FN") or
            std.mem.eql(u8, text, "F8_E4M3FNUZ")) return .f8_e4m3;
        if (std.mem.eql(u8, text, "F8_E5M2")) return .f8_e5m2;
        if (std.mem.eql(u8, text, "F8_E8M0") or
            std.mem.eql(u8, text, "F8_E8M0FNU") or
            std.mem.eql(u8, text, "UE8M0")) return .f8_e8m0;
        if (std.mem.eql(u8, text, "I64")) return .i64;
        if (std.mem.eql(u8, text, "I32")) return .i32;
        if (std.mem.eql(u8, text, "I16")) return .i16;
        if (std.mem.eql(u8, text, "I8")) return .i8;
        if (std.mem.eql(u8, text, "U64")) return .u64;
        if (std.mem.eql(u8, text, "U32")) return .u32;
        if (std.mem.eql(u8, text, "U16")) return .u16;
        if (std.mem.eql(u8, text, "U8")) return .u8;
        if (std.mem.eql(u8, text, "BOOL")) return .bool_;
        return error.UnsupportedDtype;
    }

    pub fn name(self: DType) []const u8 {
        return switch (self) {
            .f64 => "F64",
            .f32 => "F32",
            .f16 => "F16",
            .bf16 => "BF16",
            .f8_e4m3 => "F8_E4M3",
            .f8_e5m2 => "F8_E5M2",
            .f8_e8m0 => "F8_E8M0",
            .i64 => "I64",
            .i32 => "I32",
            .i16 => "I16",
            .i8 => "I8",
            .u64 => "U64",
            .u32 => "U32",
            .u16 => "U16",
            .u8 => "U8",
            .bool_ => "BOOL",
        };
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .f64, .i64, .u64 => 8,
            .f32, .i32, .u32 => 4,
            .f16, .bf16, .i16, .u16 => 2,
            .f8_e4m3, .f8_e5m2, .f8_e8m0, .i8, .u8, .bool_ => 1,
        };
    }

    pub fn isFloatingPoint(self: DType) bool {
        return switch (self) {
            .f64, .f32, .f16, .bf16, .f8_e4m3, .f8_e5m2 => true,
            else => false,
        };
    }

    /// Python `checkpoint.check_inputs` classifies only F16/BF16/F32 as floating.
    pub fn isModelFloatEligible(self: DType) bool {
        return self == .f16 or self == .bf16 or self == .f32;
    }

    pub fn safeMapDefault(self: DType) DType {
        return switch (self) {
            .f32 => .f32,
            .f16 => .f16,
            .bf16 => .bf16,
            else => .bf16,
        };
    }
};

fn bf16BitsToF32(bits: u16) f32 {
    const raw: u32 = @as(u32, bits) << 16;
    return @bitCast(raw);
}

fn f32ToBf16Bits(v: f32) u16 {
    const raw: u32 = @bitCast(v);
    if ((raw & 0x7F800000) == 0x7F800000 and (raw & 0x007FFFFF) != 0) {
        return @intCast((raw >> 16) | 0x0040);
    }
    const rounding: u32 = 0x7FFF + ((raw >> 16) & 1);
    return @intCast((raw + rounding) >> 16);
}

pub const Tensor = struct {
    allocator: std.mem.Allocator,
    dtype: DType,
    shape: []usize,
    data: []align(8) u8,

    pub fn deinit(self: *Tensor) void {
        self.allocator.free(self.data);
        self.allocator.free(self.shape);
    }

    pub fn numel(self: *const Tensor) usize {
        var n: usize = 1;
        for (self.shape) |d| n *= d;
        return n;
    }

    pub fn initZero(allocator: std.mem.Allocator, dtype: DType, shape: []const usize) !Tensor {
        var n: usize = 1;
        for (shape) |d| n = std.math.mul(usize, n, d) catch return error.ShapeOverflow;
        const bytes_len = std.math.mul(usize, n, dtype.byteSize()) catch return error.ShapeOverflow;
        const shape_copy = try allocator.dupe(usize, shape);
        errdefer allocator.free(shape_copy);
        const data = try allocator.alignedAlloc(u8, .fromByteUnits(8), bytes_len);
        @memset(data, 0);
        return .{ .allocator = allocator, .dtype = dtype, .shape = shape_copy, .data = data };
    }

    pub fn clone(self: *const Tensor, allocator: std.mem.Allocator) !Tensor {
        const shape_copy = try allocator.dupe(usize, self.shape);
        errdefer allocator.free(shape_copy);
        const data = try allocator.alignedAlloc(u8, .fromByteUnits(8), self.data.len);
        @memcpy(data, self.data);
        return .{ .allocator = allocator, .dtype = self.dtype, .shape = shape_copy, .data = data };
    }

    pub fn asF32(self: *const Tensor) ?[]const f32 {
        if (self.dtype != .f32) return null;
        const ptr: [*]const f32 = @ptrCast(@alignCast(self.data.ptr));
        return ptr[0..self.numel()];
    }

    pub fn asF16(self: *const Tensor) ?[]const f16 {
        if (self.dtype != .f16) return null;
        const ptr: [*]const f16 = @ptrCast(@alignCast(self.data.ptr));
        return ptr[0..self.numel()];
    }

    pub fn readAsF32(self: *const Tensor, index: usize) f32 {
        return switch (self.dtype) {
            .f32 => @as([*]const f32, @ptrCast(@alignCast(self.data.ptr)))[index],
            .f16 => @floatCast(@as([*]const f16, @ptrCast(@alignCast(self.data.ptr)))[index]),
            .bf16 => bf16BitsToF32(@as([*]const u16, @ptrCast(@alignCast(self.data.ptr)))[index]),
            .f64 => @floatCast(@as([*]const f64, @ptrCast(@alignCast(self.data.ptr)))[index]),
            .i8 => @floatFromInt(@as([*]const i8, @ptrCast(self.data.ptr))[index]),
            .u8 => @floatFromInt(@as([*]const u8, @ptrCast(self.data.ptr))[index]),
            .i16 => @floatFromInt(@as([*]const i16, @ptrCast(@alignCast(self.data.ptr)))[index]),
            .u16 => @floatFromInt(@as([*]const u16, @ptrCast(@alignCast(self.data.ptr)))[index]),
            .i32 => @floatFromInt(@as([*]const i32, @ptrCast(@alignCast(self.data.ptr)))[index]),
            .u32 => @floatFromInt(@as([*]const u32, @ptrCast(@alignCast(self.data.ptr)))[index]),
            .i64 => @floatFromInt(@as([*]const i64, @ptrCast(@alignCast(self.data.ptr)))[index]),
            .u64 => @floatFromInt(@as([*]const u64, @ptrCast(@alignCast(self.data.ptr)))[index]),
            .bool_ => if (@as([*]const u8, @ptrCast(self.data.ptr))[index] != 0) 1.0 else 0.0,
            .f8_e4m3, .f8_e5m2, .f8_e8m0 => 0.0,
        };
    }

    pub fn writeFromF32(self: *Tensor, index: usize, value: f32) !void {
        switch (self.dtype) {
            .f32 => @as([*]f32, @ptrCast(@alignCast(self.data.ptr)))[index] = value,
            .f16 => @as([*]f16, @ptrCast(@alignCast(self.data.ptr)))[index] = @floatCast(value),
            .bf16 => @as([*]u16, @ptrCast(@alignCast(self.data.ptr)))[index] = f32ToBf16Bits(value),
            .f64 => @as([*]f64, @ptrCast(@alignCast(self.data.ptr)))[index] = @floatCast(value),
            .i8 => @as([*]i8, @ptrCast(self.data.ptr))[index] = @intFromFloat(std.math.clamp(std.math.trunc(value), -128.0, 127.0)),
            .u8 => @as([*]u8, @ptrCast(self.data.ptr))[index] = @intFromFloat(std.math.clamp(std.math.trunc(value), 0.0, 255.0)),
            .i16 => @as([*]i16, @ptrCast(@alignCast(self.data.ptr)))[index] = @intFromFloat(std.math.clamp(std.math.trunc(value), -32768.0, 32767.0)),
            .u16 => @as([*]u16, @ptrCast(@alignCast(self.data.ptr)))[index] = @intFromFloat(std.math.clamp(std.math.trunc(value), 0.0, 65535.0)),
            .i32 => @as([*]i32, @ptrCast(@alignCast(self.data.ptr)))[index] = @intFromFloat(std.math.clamp(std.math.trunc(value), -2147483648.0, 2147483647.0)),
            .u32 => @as([*]u32, @ptrCast(@alignCast(self.data.ptr)))[index] = @intFromFloat(std.math.clamp(std.math.trunc(value), 0.0, 4294967295.0)),
            .i64 => @as([*]i64, @ptrCast(@alignCast(self.data.ptr)))[index] = @intFromFloat(std.math.trunc(value)),
            .u64 => @as([*]u64, @ptrCast(@alignCast(self.data.ptr)))[index] = @intFromFloat(std.math.clamp(std.math.trunc(value), 0.0, 18446744073709551615.0)),
            .bool_ => @as([*]u8, @ptrCast(self.data.ptr))[index] = if (value != 0.0) 1 else 0,
            .f8_e4m3, .f8_e5m2, .f8_e8m0 => return error.UnsupportedDtypeConversion,
        }
    }

    pub fn toDType(self: *const Tensor, allocator: std.mem.Allocator, target: DType) !Tensor {
        if (target == self.dtype) return try self.clone(allocator);
        if (target == .f8_e4m3 or target == .f8_e5m2 or target == .f8_e8m0) return error.UnsupportedDtypeConversion;
        var out = try Tensor.initZero(allocator, target, self.shape);
        errdefer out.deinit();
        const n = self.numel();
        for (0..n) |i| try out.writeFromF32(i, self.readAsF32(i));
        return out;
    }

    pub fn toF32Alloc(self: *const Tensor, allocator: std.mem.Allocator) ![]f32 {
        var out = try self.toDType(allocator, .f32);
        defer out.deinit();
        const n = self.numel();
        const result = try allocator.alloc(f32, n);
        const src = out.asF32().?;
        @memcpy(result, src);
        return result;
    }

    pub fn toF16Alloc(self: *const Tensor, allocator: std.mem.Allocator) ![]f16 {
        var out = try self.toDType(allocator, .f16);
        defer out.deinit();
        const n = self.numel();
        const result = try allocator.alloc(f16, n);
        const src = out.asF16().?;
        @memcpy(result, src);
        return result;
    }
};

pub const F32View = struct {
    data: []const f32,
    dims: []const usize,
};

pub const F16View = struct {
    data: []const f16,
    dims: []const usize,
};

pub const TensorView = union(enum) {
    f32: F32View,
    f16: F16View,
};

pub const SafetensorsEntry = struct {
    dtype: DType,
    shape: []const usize,
    data_start: usize,
    data_end: usize,
};

pub const SafetensorsFile = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    arena: std.heap.ArenaAllocator,
    entries: std.StringHashMapUnmanaged(SafetensorsEntry),
    bytes: []const u8,
    file: ?std.Io.File,
    map: ?std.Io.File.MemoryMap,

    fn initFromBytes(allocator: std.mem.Allocator, io: std.Io, bytes: []const u8) !SafetensorsFile {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        if (bytes.len < 8) return error.InvalidSafetensors;
        const header_len_u64 = std.mem.readInt(u64, bytes[0..8], .little);
        if (header_len_u64 > 256 * 1024 * 1024) return error.InvalidSafetensors;
        const header_len: usize = @intCast(header_len_u64);
        if (8 + header_len > bytes.len) return error.InvalidSafetensors;
        var header = try parseJson(a, bytes[8 .. 8 + header_len]);
        // Header JSON is owned by the arena; do not deinit it separately.
        const header_obj = switch (header) {
            .object => |*obj| obj,
            else => return error.InvalidSafetensors,
        };
        _ = &header;
        const data_start = 8 + header_len;
        const data_len = bytes.len - data_start;
        var entries: std.StringHashMapUnmanaged(SafetensorsEntry) = .empty;
        errdefer entries.deinit(a);
        var it = header_obj.iterator();
        while (it.next()) |hdr_entry| {
            const key = hdr_entry.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) continue;
            const val = hdr_entry.value_ptr;
            if (val.* != .object) return error.InvalidSafetensors;
            const dtype_val = val.get("dtype") orelse return error.InvalidSafetensors;
            const dtype_str = dtype_val.asString() orelse return error.InvalidSafetensors;
            const dtype = DType.fromName(dtype_str) catch return error.UnsupportedDtype;
            const shape_val = val.get("shape") orelse return error.InvalidSafetensors;
            const shape_arr = shape_val.asArray() orelse return error.InvalidSafetensors;
            var numel: usize = 1;
            var shape = try a.alloc(usize, shape_arr.len);
            for (shape_arr, 0..) |dim_val, i| {
                const dim_int = dim_val.asInteger() orelse return error.InvalidSafetensors;
                if (dim_int < 0) return error.InvalidSafetensors;
                const dim: usize = @intCast(dim_int);
                shape[i] = dim;
                numel = std.math.mul(usize, numel, dim) catch return error.InvalidSafetensors;
            }
            const offsets_val = val.get("data_offsets") orelse return error.InvalidSafetensors;
            const offsets = offsets_val.asArray() orelse return error.InvalidSafetensors;
            if (offsets.len != 2) return error.InvalidSafetensors;
            const start_int = offsets[0].asInteger() orelse return error.InvalidSafetensors;
            const end_int = offsets[1].asInteger() orelse return error.InvalidSafetensors;
            if (start_int < 0 or end_int < 0 or end_int < start_int) return error.InvalidSafetensors;
            const start: usize = std.math.cast(usize, start_int) orelse return error.InvalidSafetensors;
            const end: usize = std.math.cast(usize, end_int) orelse return error.InvalidSafetensors;
            if (end > data_len) return error.InvalidSafetensors;
            const expected = std.math.mul(usize, numel, dtype.byteSize()) catch return error.InvalidSafetensors;
            if (end - start != expected) return error.InvalidSafetensors;
            try entries.put(a, key, .{ .dtype = dtype, .shape = shape, .data_start = start, .data_end = end });
        }
        return .{
            .allocator = allocator,
            .io = io,
            .arena = arena,
            .entries = entries,
            .bytes = bytes,
            .file = null,
            .map = null,
        };
    }

    pub fn open(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !SafetensorsFile {
        var file = try openFileAny(io, path, .{ .mode = .read_only });
        errdefer file.close(io);
        const st = try file.stat(io);
        if (st.kind != .file) return error.InvalidSafetensors;
        if (st.size < 8 or st.size > std.math.maxInt(usize)) return error.InvalidSafetensors;
        const len: usize = @intCast(st.size);
        var map = try file.createMemoryMap(io, .{
            .len = len,
            .protection = .{ .read = true, .write = false },
            .populate = false,
        });
        errdefer map.destroy(io);
        var sf = try SafetensorsFile.initFromBytes(allocator, io, map.memory[0..len]);
        sf.file = file;
        sf.map = map;
        return sf;
    }

    pub fn openBytes(allocator: std.mem.Allocator, io: std.Io, bytes: []const u8) !SafetensorsFile {
        return try SafetensorsFile.initFromBytes(allocator, io, bytes);
    }

    pub fn deinit(self: *SafetensorsFile) void {
        self.entries.deinit(self.arena.allocator());
        if (self.map) |*m| m.destroy(self.io);
        if (self.file) |f| f.close(self.io);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn entry(self: *const SafetensorsFile, name: []const u8) ?SafetensorsEntry {
        return self.entries.get(name);
    }

    pub fn loadTensor(self: *const SafetensorsFile, allocator: std.mem.Allocator, name: []const u8) !Tensor {
        const meta = self.entries.get(name) orelse return error.TensorNotFound;
        const data_start = blk: {
            const header_len_u64 = std.mem.readInt(u64, self.bytes[0..8], .little);
            break :blk 8 + @as(usize, @intCast(header_len_u64));
        };
        const byte_len = meta.data_end - meta.data_start;
        const shape_copy = try allocator.dupe(usize, meta.shape);
        errdefer allocator.free(shape_copy);
        const data = try allocator.alignedAlloc(u8, .fromByteUnits(8), byte_len);
        errdefer allocator.free(data);
        const src_start = data_start + meta.data_start;
        @memcpy(data, self.bytes[src_start .. src_start + byte_len]);
        return .{ .allocator = allocator, .dtype = meta.dtype, .shape = shape_copy, .data = data };
    }
};

pub const SAFE_DTYPE_MAP = struct {
    pub fn map(dtype: DType) DType {
        return switch (dtype) {
            .bf16 => .bf16,
            .f16 => .f16,
            .f32 => .f32,
            else => .bf16,
        };
    }
};

pub const MmapEmbeddingTable = struct {
    allocator: std.mem.Allocator,
    table: Tensor,
    scale: ?Tensor,
    out_dtype: DType,
    weight_name: []u8,

    pub fn deinit(self: *MmapEmbeddingTable) void {
        self.table.deinit();
        if (self.scale) |*s| s.deinit();
        self.allocator.free(self.weight_name);
        self.* = undefined;
    }

    fn scaleForRow(self: *const MmapEmbeddingTable, id: usize) f32 {
        const scale = self.scale orelse return 1.0;
        const sn = if (scale.shape.len > 0) scale.shape[0] else 0;
        const stride: usize = if (sn == 0) 0 else scale.numel() / sn;
        if (id >= sn) return 1.0;
        return scale.readAsF32(id * stride);
    }

    pub fn gather(self: *const MmapEmbeddingTable, allocator: std.mem.Allocator, ids: []const u64, ids_shape: []const usize) !Tensor {
        if (self.table.shape.len != 2) return error.InvalidEmbeddingTable;
        const rows = self.table.shape[0];
        const dim = self.table.shape[1];
        if (self.scale) |scale| {
            if (scale.shape.len == 0) return error.InvalidEmbeddingTable;
            const sn = scale.shape[0];
            if (scale.numel() != sn and scale.numel() != sn * dim) return error.InvalidEmbeddingTable;
            if (sn < rows) return error.InvalidEmbeddingTable;
        }
        var out_shape = try allocator.alloc(usize, ids_shape.len + 1);
        defer allocator.free(out_shape);
        @memcpy(out_shape[0..ids_shape.len], ids_shape);
        out_shape[ids_shape.len] = dim;
        var out = try Tensor.initZero(allocator, self.out_dtype, out_shape);
        errdefer out.deinit();
        for (ids, 0..) |raw_id, id_idx| {
            if (raw_id >= rows) return error.EmbeddingIndexOutOfRange;
            const id: usize = @intCast(raw_id);
            const scale = if (self.scale != null) self.scaleForRow(id) else 1.0;
            for (0..dim) |d| {
                const value = self.table.readAsF32(id * dim + d) * scale;
                try out.writeFromF32(id_idx * dim + d, value);
            }
        }
        return out;
    }

    pub fn gatherF32(self: *const MmapEmbeddingTable, allocator: std.mem.Allocator, ids: []const u64, ids_shape: []const usize) ![]f32 {
        var t = try self.gather(allocator, ids, ids_shape);
        defer t.deinit();
        return try t.toF32Alloc(allocator);
    }
};

pub const EmbeddingShard = struct {
    r0: usize,
    r1: usize,
    tensor: Tensor,

    pub fn deinit(self: *EmbeddingShard) void {
        self.tensor.deinit();
    }
};

pub const ShardedMmapEmbeddingTable = struct {
    allocator: std.mem.Allocator,
    shards: []EmbeddingShard,
    total_rows: usize,
    dim: usize,
    out_dtype: DType,
    weight_name: []u8,

    pub fn deinit(self: *ShardedMmapEmbeddingTable) void {
        for (self.shards) |*s| s.deinit();
        self.allocator.free(self.shards);
        self.allocator.free(self.weight_name);
        self.* = undefined;
    }

    pub fn releaseShards(self: *ShardedMmapEmbeddingTable) void {
        for (self.shards) |*s| s.deinit();
        self.allocator.free(self.shards);
        self.shards = &.{};
        self.total_rows = 0;
        self.dim = 0;
    }

    pub fn gather(self: *const ShardedMmapEmbeddingTable, allocator: std.mem.Allocator, ids: []const u64, ids_shape: []const usize) !Tensor {
        var out_shape = try allocator.alloc(usize, ids_shape.len + 1);
        defer allocator.free(out_shape);
        @memcpy(out_shape[0..ids_shape.len], ids_shape);
        out_shape[ids_shape.len] = self.dim;
        var out = try Tensor.initZero(allocator, self.out_dtype, out_shape);
        errdefer out.deinit();
        for (ids, 0..) |raw_id, id_idx| {
            if (raw_id >= self.total_rows) return error.EmbeddingIndexOutOfRange;
            const id: usize = @intCast(raw_id);
            var found = false;
            for (self.shards) |*shard| {
                if (id >= shard.r0 and id < shard.r1) {
                    const local = id - shard.r0;
                    for (0..self.dim) |d| {
                        try out.writeFromF32(id_idx * self.dim + d, shard.tensor.readAsF32(local * self.dim + d));
                    }
                    found = true;
                    break;
                }
            }
            if (!found) return error.InvalidEmbeddingTable;
        }
        return out;
    }

    pub fn gatherF32(self: *const ShardedMmapEmbeddingTable, allocator: std.mem.Allocator, ids: []const u64, ids_shape: []const usize) ![]f32 {
        var t = try self.gather(allocator, ids, ids_shape);
        defer t.deinit();
        return try t.toF32Alloc(allocator);
    }
};

pub const HY_V4_FLASH_KEY_RENAMES = [_][2][]const u8{
    .{ ".self_attn.sinks", ".self_attn.learnable_sink_param" },
    .{ ".self_attn.gate_proj.", ".self_attn.linear_gate." },
    .{ ".post_self_attn_layernorm.", ".self_attn.post_proj_norm." },
    .{ ".post_mlp_layernorm.", ".mlp.post_fc2_norm." },
    .{ ".mlp.pre_expert_proj.", ".mlp.routed_expert_down_proj." },
    .{ ".mlp.post_expert_proj.", ".mlp.routed_expert_up_proj." },
    .{ ".attn_hc.fn", ".hc_attn_layer.hc_pre.hc_fn" },
    .{ ".attn_hc.base", ".hc_attn_layer.hc_pre.hc_base" },
    .{ ".attn_hc.scale", ".hc_attn_layer.hc_pre.hc_scale" },
    .{ ".ffn_hc.fn", ".hc_mlp_layer.hc_pre.hc_fn" },
    .{ ".ffn_hc.base", ".hc_mlp_layer.hc_pre.hc_base" },
    .{ ".ffn_hc.scale", ".hc_mlp_layer.hc_pre.hc_scale" },
    .{ ".hc_head.hc_fn", ".hc_head.hc_head_fn" },
    .{ ".hc_head.hc_base", ".hc_head.hc_head_base" },
    .{ ".hc_head.hc_scale", ".hc_head.hc_head_scale" },
};

pub const DEFAULT_MMAP_PATTERNS = [_][]const u8{
    "engram_layer\\.multi_head_embedding\\.embedding\\.weight$",
    "ngram_embedding\\.shard_\\d+\\.weight$",
    "ple_embedding\\..*\\.weight$",
};

pub const ModelDType = enum { auto, bfloat16, float16, float32 };

pub fn resolveModelDtype(model_dtype: []const u8) !ModelDType {
    const trimmed = std.mem.trim(u8, model_dtype, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(trimmed, "auto")) return .auto;
    if (std.ascii.eqlIgnoreCase(trimmed, "bfloat16") or std.ascii.eqlIgnoreCase(trimmed, "bf16")) return .bfloat16;
    if (std.ascii.eqlIgnoreCase(trimmed, "float16") or std.ascii.eqlIgnoreCase(trimmed, "fp16")) return .float16;
    if (std.ascii.eqlIgnoreCase(trimmed, "float32") or std.ascii.eqlIgnoreCase(trimmed, "fp32")) return .float32;
    return error.UnsupportedModelDtype;
}

pub fn readConfigDict(allocator: std.mem.Allocator, io: std.Io, src: []const u8) !JsonValue {
    const cfg_path = try pathJoin(allocator, src, "config.json");
    defer allocator.free(cfg_path);
    if (!try pathIsFile(io, allocator, cfg_path)) {
        return .{ .object = JsonObject.empty };
    }
    return try readJsonFile(allocator, io, cfg_path, 256 * 1024 * 1024);
}

const MULTIMODAL_MODEL_TYPES = [_][]const u8{
    "hy_v4_flash",
    "hy_v4_vl",
    "qwen3_vl",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen4_moe",
    "qwen4_moe_text",
};

const MULTIMODAL_ARCH_SUFFIXES = [_][]const u8{
    "ForConditionalGeneration",
    "ForVision2Seq",
    "ForImageTextToText",
};

pub fn isMultimodalConfig(cfg: *const JsonValue) bool {
    if (cfg.get("model_type")) |mt_val| {
        if (mt_val.* == .string) {
            var buf: [64]u8 = undefined;
            const raw = mt_val.string;
            if (raw.len <= buf.len) {
                for (raw, 0..) |c, i| buf[i] = std.ascii.toLower(c);
                const lower = buf[0..raw.len];
                for (MULTIMODAL_MODEL_TYPES) |mt| {
                    if (std.mem.eql(u8, lower, mt)) return true;
                }
            }
        }
    }
    if (cfg.get("architectures")) |arch_val| {
        if (arch_val.* == .array) {
            for (arch_val.array) |a| {
                if (a == .string) {
                    for (MULTIMODAL_ARCH_SUFFIXES) |suffix| {
                        if (std.mem.endsWith(u8, a.string, suffix)) return true;
                    }
                }
            }
        }
    }
    return false;
}

fn replaceAllAlloc(allocator: std.mem.Allocator, base: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    var out = std.Io.Writer.Allocating.init(allocator);
    errdefer out.deinit();
    var rest = base;
    while (std.mem.indexOf(u8, rest, needle)) |idx| {
        try out.writer.writeAll(rest[0..idx]);
        try out.writer.writeAll(replacement);
        rest = rest[idx + needle.len ..];
    }
    try out.writer.writeAll(rest);
    return try out.toOwnedSlice();
}

pub fn candidateCheckpointKeys(allocator: std.mem.Allocator, name: []const u8, model_type: ?[]const u8) ![][]u8 {
    _ = model_type;
    var prefixes = std.ArrayList([]u8).empty;
    defer {
        for (prefixes.items) |p| allocator.free(p);
        prefixes.deinit(allocator);
    }
    try prefixes.append(allocator, try allocator.dupe(u8, name));
    if (std.mem.startsWith(u8, name, "model.language_model.")) {
        const rest = name["model.language_model.".len..];
        const with_model = try std.fmt.allocPrint(allocator, "model.{s}", .{rest});
        try prefixes.append(allocator, with_model);
        try prefixes.append(allocator, try allocator.dupe(u8, rest));
    } else if (std.mem.startsWith(u8, name, "language_model.")) {
        const rest = name["language_model.".len..];
        try prefixes.append(allocator, try allocator.dupe(u8, rest));
        try prefixes.append(allocator, try std.fmt.allocPrint(allocator, "model.{s}", .{rest}));
    } else if (std.mem.startsWith(u8, name, "model.")) {
        const rest = name["model.".len..];
        try prefixes.append(allocator, try std.fmt.allocPrint(allocator, "model.language_model.{s}", .{rest}));
    } else {
        try prefixes.append(allocator, try std.fmt.allocPrint(allocator, "model.{s}", .{name}));
        try prefixes.append(allocator, try std.fmt.allocPrint(allocator, "model.language_model.{s}", .{name}));
    }
    if (std.mem.startsWith(u8, name, "model.vision_tower.")) {
        const rest = name["model.vision_tower.".len..];
        try prefixes.append(allocator, try std.fmt.allocPrint(allocator, "vit.{s}", .{rest}));
    } else if (std.mem.startsWith(u8, name, "vit.")) {
        const rest = name["vit.".len..];
        try prefixes.append(allocator, try std.fmt.allocPrint(allocator, "model.vision_tower.{s}", .{rest}));
    }

    var result = std.ArrayList([]u8).empty;
    errdefer {
        for (result.items) |p| allocator.free(p);
        result.deinit(allocator);
    }
    var seen = std.StringHashMapUnmanaged(void).empty;
    defer {
        var seen_it = seen.keyIterator();
        while (seen_it.next()) |k| allocator.free(k.*);
        seen.deinit(allocator);
    }
    const push = struct {
        fn call(a: std.mem.Allocator, list: *std.ArrayList([]u8), seen_map: *std.StringHashMapUnmanaged(void), cand: []const u8) !void {
            if (seen_map.contains(cand)) {
                return;
            }
            const key = try a.dupe(u8, cand);
            errdefer a.free(key);
            try seen_map.put(a, key, {});
            try list.append(a, try a.dupe(u8, cand));
        }
    }.call;

    for (prefixes.items) |base| {
        try push(allocator, &result, &seen, base);
        for (HY_V4_FLASH_KEY_RENAMES) |pair| {
            if (std.mem.indexOf(u8, base, pair[0]) != null) {
                const replaced = try replaceAllAlloc(allocator, base, pair[0], pair[1]);
                defer allocator.free(replaced);
                try push(allocator, &result, &seen, replaced);
            }
            if (std.mem.indexOf(u8, base, pair[1]) != null) {
                const replaced = try replaceAllAlloc(allocator, base, pair[1], pair[0]);
                defer allocator.free(replaced);
                try push(allocator, &result, &seen, replaced);
            }
        }
    }
    return try result.toOwnedSlice(allocator);
}

pub fn freeCandidateKeys(allocator: std.mem.Allocator, keys: [][]u8) void {
    for (keys) |k| allocator.free(k);
    allocator.free(keys);
}

pub const TokenizerSource = struct {
    path: []u8,
    prefer_fast: bool,
    used_compat: bool,
    auto_map_present: bool,

    pub fn deinit(self: *TokenizerSource, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
    }
};

pub fn resolveTokenizerSource(allocator: std.mem.Allocator, io: std.Io, src: []const u8, trust_remote_code: bool) !TokenizerSource {
    const src_resolved = try resolvePathAlloc(allocator, io, src, false);
    errdefer allocator.free(src_resolved);
    const src_is_dir = try pathIsDir(io, allocator, src_resolved);
    if (!trust_remote_code and src_is_dir) {
        const tok_cfg_path = try pathJoin(allocator, src_resolved, "tokenizer_config.json");
        defer allocator.free(tok_cfg_path);
        if (try pathIsFile(io, allocator, tok_cfg_path)) {
            var tok_cfg = readJsonFile(allocator, io, tok_cfg_path, 64 * 1024 * 1024) catch return error.InvalidTokenizerConfig;
            defer tok_cfg.deinit(allocator);
            if (tok_cfg != .object) return error.InvalidTokenizerConfig;
            if (tok_cfg.get("auto_map") != null) {
                const compat = try pathJoin(allocator, src_resolved, "tokenizer-compat");
                defer allocator.free(compat);
                const compat_tok = try pathJoin(allocator, compat, "tokenizer.json");
                defer allocator.free(compat_tok);
                if (try pathIsFile(io, allocator, compat_tok)) {
                    const p = try resolvePathAlloc(allocator, io, compat, true);
                    allocator.free(src_resolved);
                    return .{ .path = p, .prefer_fast = true, .used_compat = true, .auto_map_present = true };
                }
                const local_tok = try pathJoin(allocator, src_resolved, "tokenizer.json");
                defer allocator.free(local_tok);
                if (try pathIsFile(io, allocator, local_tok)) {
                    return .{ .path = src_resolved, .prefer_fast = true, .used_compat = false, .auto_map_present = true };
                }
                return .{ .path = src_resolved, .prefer_fast = false, .used_compat = false, .auto_map_present = true };
            }
        }
    }
    const tok_json = try pathJoin(allocator, src_resolved, "tokenizer.json");
    defer allocator.free(tok_json);
    const prefer_fast = try pathIsFile(io, allocator, tok_json);
    return .{ .path = src_resolved, .prefer_fast = prefer_fast, .used_compat = false, .auto_map_present = false };
}

pub const Checkpoint = struct {
    child_allocator: std.mem.Allocator,
    io: std.Io,
    arena: std.heap.ArenaAllocator,
    src: []const u8,
    config: JsonValue,
    model_type: ?[]const u8,
    weight_map: std.StringHashMapUnmanaged([]const u8),
    handles: std.StringHashMapUnmanaged(*SafetensorsFile),

    pub fn open(allocator: std.mem.Allocator, io: std.Io, src_path: []const u8) !Checkpoint {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const src = resolvePathAlloc(a, io, src_path, true) catch |err| switch (err) {
            error.FileNotFound, error.NotDir => return error.ModelNotFound,
            else => return err,
        };
        if (!try pathIsDir(io, a, src)) return error.ModelNotFound;

        const cfg_path = try pathJoin(a, src, "config.json");
        defer a.free(cfg_path);
        var config: JsonValue = undefined;
        if (try pathIsFile(io, a, cfg_path)) {
            config = readJsonFile(a, io, cfg_path, 256 * 1024 * 1024) catch return error.InvalidModelConfig;
            if (config != .object) return error.InvalidModelConfig;
        } else {
            config = .{ .object = JsonObject.empty };
        }

        var model_type: ?[]const u8 = null;
        if (config.get("model_type")) |mt| {
            if (mt.* == .string) model_type = mt.string;
        }

        var weight_map: std.StringHashMapUnmanaged([]const u8) = .empty;
        errdefer weight_map.deinit(a);
        var handles: std.StringHashMapUnmanaged(*SafetensorsFile) = .empty;
        errdefer {
            var hit = handles.iterator();
            while (hit.next()) |e| {
                e.value_ptr.*.deinit();
                allocator.destroy(e.value_ptr.*);
            }
            handles.deinit(a);
        }

        const idx_path = try pathJoin(a, src, "model.safetensors.index.json");
        defer a.free(idx_path);
        const idx_meta = try statPath(allocator, io, idx_path, true);
        const has_idx = idx_meta != null or (try statPath(allocator, io, idx_path, false)) != null;
        if (has_idx) {
            const idx_bytes = try readFileAlloc(io, allocator, idx_path, 256 * 1024 * 1024);
            defer allocator.free(idx_bytes);
            var idx_json = parseJson(a, idx_bytes) catch return error.InvalidModelConfig;
            if (idx_json != .object) return error.InvalidModelConfig;
            const wm_val = idx_json.get("weight_map") orelse return error.InvalidModelConfig;
            const wm_obj = switch (wm_val.*) {
                .object => |*o| o,
                else => return error.InvalidModelConfig,
            };
            if (wm_obj.count() == 0) return error.InvalidModelConfig;
            var wit = wm_obj.iterator();
            while (wit.next()) |entry| {
                const name = entry.key_ptr.*;
                if (name.len == 0) return error.InvalidModelConfig;
                const shard = entry.value_ptr.asString() orelse return error.InvalidModelConfig;
                if (!std.mem.endsWith(u8, shard, ".safetensors")) return error.InvalidModelConfig;
                if (shard.len == 0 or shard[0] == '/' or std.mem.eql(u8, shard, ".")) return error.InvalidModelConfig;
                var comp_it = std.mem.splitScalar(u8, shard, '/');
                while (comp_it.next()) |comp| {
                    if (std.mem.eql(u8, comp, "..")) return error.InvalidModelConfig;
                }
                try weight_map.put(a, name, shard);
            }
        } else {
            const shard_path = try pathJoin(a, src, "model.safetensors");
            defer a.free(shard_path);
            const sf_ptr = try allocator.create(SafetensorsFile);
            errdefer allocator.destroy(sf_ptr);
            sf_ptr.* = SafetensorsFile.open(allocator, io, shard_path) catch |err| switch (err) {
                error.FileNotFound, error.NotDir => return error.ModelNotFound,
                else => return err,
            };
            errdefer sf_ptr.deinit();
            const shard_name = try a.dupe(u8, "model.safetensors");
            try handles.put(a, shard_name, sf_ptr);
            var eit = sf_ptr.entries.iterator();
            while (eit.next()) |entry| {
                try weight_map.put(a, entry.key_ptr.*, shard_name);
            }
        }

        return .{
            .child_allocator = allocator,
            .io = io,
            .arena = arena,
            .src = src,
            .config = config,
            .model_type = model_type,
            .weight_map = weight_map,
            .handles = handles,
        };
    }

    pub fn deinit(self: *Checkpoint) void {
        var hit = self.handles.iterator();
        while (hit.next()) |e| {
            e.value_ptr.*.deinit();
            self.child_allocator.destroy(e.value_ptr.*);
        }
        self.handles.deinit(self.arena.allocator());
        self.weight_map.deinit(self.arena.allocator());
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn getHandle(self: *Checkpoint, shard: []const u8) !*SafetensorsFile {
        if (self.handles.get(shard)) |h| return h;
        const a = self.arena.allocator();
        const shard_path = try pathJoin(self.child_allocator, self.src, shard);
        defer self.child_allocator.free(shard_path);
        const ptr = try self.child_allocator.create(SafetensorsFile);
        errdefer self.child_allocator.destroy(ptr);
        ptr.* = SafetensorsFile.open(self.child_allocator, self.io, shard_path) catch |err| switch (err) {
            error.FileNotFound, error.NotDir => return error.MissingModelShard,
            else => return err,
        };
        errdefer ptr.deinit();
        try self.handles.put(a, shard, ptr);
        return ptr;
    }

    pub fn resolveKey(self: *Checkpoint, full_name: []const u8) !?[]const u8 {
        const cands = try candidateCheckpointKeys(self.child_allocator, full_name, self.model_type);
        defer freeCandidateKeys(self.child_allocator, cands);
        for (cands) |cand| {
            if (self.weight_map.getKey(cand)) |key| return key;
        }
        return null;
    }

    pub fn loadTensorByName(self: *Checkpoint, allocator: std.mem.Allocator, key: []const u8) !Tensor {
        const shard = self.weight_map.get(key) orelse return error.TensorNotFound;
        const handle = try self.getHandle(shard);
        return try handle.loadTensor(allocator, key);
    }

    pub fn loadTensorResolved(self: *Checkpoint, allocator: std.mem.Allocator, full_name: []const u8) !?Tensor {
        const key = (try self.resolveKey(full_name)) orelse return null;
        return try self.loadTensorByName(allocator, key);
    }

    pub fn shardNames(self: *Checkpoint, allocator: std.mem.Allocator) ![][]u8 {
        var set = std.StringHashMapUnmanaged(void).empty;
        defer set.deinit(allocator);
        var it = self.weight_map.iterator();
        while (it.next()) |e| {
            if (!set.contains(e.value_ptr.*)) try set.put(allocator, e.value_ptr.*, {});
        }
        var names = std.ArrayList([]u8).empty;
        errdefer {
            for (names.items) |n| allocator.free(n);
            names.deinit(allocator);
        }
        var kit = set.keyIterator();
        while (kit.next()) |k| try names.append(allocator, try allocator.dupe(u8, k.*));
        std.mem.sort([]u8, names.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);
        return try names.toOwnedSlice(allocator);
    }

    pub fn maybeBuildShardedMmap(self: *Checkpoint, allocator: std.mem.Allocator, full_name: []const u8, target_dtype: ?DType) !?ShardedMmapEmbeddingTable {
        const cands = try candidateCheckpointKeys(allocator, full_name, self.model_type);
        defer freeCandidateKeys(allocator, cands);
        var matched_base: ?[]const u8 = null;
        for (cands) |cand| {
            if (!std.mem.endsWith(u8, cand, ".weight")) continue;
            const base = cand[0 .. cand.len - ".weight".len];
            const probe = try std.fmt.allocPrint(allocator, "{s}.shard_0.weight", .{base});
            defer allocator.free(probe);
            if (self.weight_map.contains(probe)) {
                matched_base = cand[0..base.len];
                break;
            }
        }
        const base = matched_base orelse return null;
        // Point base at the stable checkpoint key when possible.
        var base_key: []const u8 = base;
        if (self.weight_map.getKey(base)) |k| base_key = k;

        const ShardItem = struct { idx: u32, key: []const u8 };
        var items = std.ArrayList(ShardItem).empty;
        defer items.deinit(allocator);
        var it = self.weight_map.iterator();
        while (it.next()) |e| {
            const key = e.key_ptr.*;
            if (!std.mem.startsWith(u8, key, base_key)) continue;
            if (!std.mem.endsWith(u8, key, ".weight")) continue;
            const mid = key[base_key.len .. key.len - ".weight".len];
            if (!std.mem.startsWith(u8, mid, ".shard_")) continue;
            const digits = mid[".shard_".len..];
            if (digits.len == 0) continue;
            var all_digits = true;
            for (digits) |c| {
                if (c < '0' or c > '9') {
                    all_digits = false;
                    break;
                }
            }
            if (!all_digits) continue;
            const idx = std.fmt.parseInt(u32, digits, 10) catch continue;
            try items.append(allocator, .{ .idx = idx, .key = key });
        }
        if (items.items.len == 0) return null;
        std.mem.sort(ShardItem, items.items, {}, struct {
            fn lt(_: void, a: ShardItem, b: ShardItem) bool {
                return a.idx < b.idx;
            }
        }.lt);

        var shards = std.ArrayList(EmbeddingShard).empty;
        errdefer {
            for (shards.items) |*s| s.deinit();
            shards.deinit(allocator);
        }
        var r0: usize = 0;
        var dim: usize = 0;
        var eff_dtype: DType = target_dtype orelse .bf16;
        for (items.items, 0..) |item, i| {
            var tensor = try self.loadTensorByName(allocator, item.key);
            errdefer tensor.deinit();
            if (tensor.shape.len != 2) return null;
            if (i == 0) {
                dim = tensor.shape[1];
                if (target_dtype == null) eff_dtype = SAFE_DTYPE_MAP.map(tensor.dtype);
            } else if (tensor.shape[1] != dim) {
                return error.InvalidEmbeddingShards;
            }
            const r1 = r0 + tensor.shape[0];
            try shards.append(allocator, .{ .r0 = r0, .r1 = r1, .tensor = tensor });
            r0 = r1;
        }
        const weight_name = try std.fmt.allocPrint(allocator, "{s}.weight", .{base_key});
        return ShardedMmapEmbeddingTable{
            .allocator = allocator,
            .shards = try shards.toOwnedSlice(allocator),
            .total_rows = r0,
            .dim = dim,
            .out_dtype = eff_dtype,
            .weight_name = weight_name,
        };
    }
};

fn entryIndicatesPackedSource(name: []const u8, dtype: DType) bool {
    if (dtype == .f8_e4m3 or dtype == .f8_e8m0) return true;
    if (dtype == .i8 or dtype == .u8) {
        return std.mem.endsWith(u8, name, ".weight") or std.mem.endsWith(u8, name, "_weight");
    }
    return false;
}

pub fn safetensorsLooksPacked(sf: *const SafetensorsFile) bool {
    var it = sf.entries.iterator();
    while (it.next()) |entry| {
        if (entryIndicatesPackedSource(entry.key_ptr.*, entry.value_ptr.dtype)) return true;
    }
    return false;
}

fn checkpointLooksPacked(allocator: std.mem.Allocator, cp: *Checkpoint) !bool {
    const shard_names = try cp.shardNames(allocator);
    defer {
        for (shard_names) |name| allocator.free(name);
        allocator.free(shard_names);
    }
    for (shard_names) |shard| {
        const handle = try cp.getHandle(shard);
        var it = handle.entries.iterator();
        while (it.next()) |entry| {
            if (entryIndicatesPackedSource(entry.key_ptr.*, entry.value_ptr.dtype)) return true;
        }
    }
    return false;
}

fn nonTextConfigKey(key: []const u8) bool {
    const tokens = [_][]const u8{
        "engram", "ngram", "mtp", "vision", "visual", "audio", "speech",
        "aligner", "image", "projector", "multimodal", "multi_modal", "dfly",
        "dflash", "dspark", "depthformer", "nextn", "liquid_codec",
    };
    for (tokens) |token| {
        if (std.mem.indexOf(u8, key, token) != null) return true;
    }
    if (std.mem.indexOf(u8, key, "vit") != null) return true;
    return false;
}

fn filteredV6NameEligible(name: []const u8) bool {
    if (std.mem.indexOf(u8, name, "embed") != null) return false;
    if (std.mem.indexOf(u8, name, "lm_head") != null) return false;
    if (std.mem.indexOf(u8, name, "norm") != null) return false;
    if (std.mem.indexOf(u8, name, "router") != null) return false;
    if (std.mem.indexOf(u8, name, "indexer") != null) return false;
    if (std.mem.indexOf(u8, name, "conv1d") != null) return false;
    if (std.mem.indexOf(u8, name, "hyper_connection") != null) return false;
    if (std.mem.indexOf(u8, name, "shared_expert_gate") != null) return false;
    if (std.mem.indexOf(u8, name, ".mlp.gate.") != null or std.mem.endsWith(u8, name, ".mlp.gate")) return false;
    const non_text_segments = [_][]const u8{
        ".visual.", ".mtp.", ".vit.", ".vision_tower.", ".dfly_layers.",
        "ngram_embedding.shard_", "engram_layer.multi_head_embedding",
    };
    for (non_text_segments) |segment| {
        if (std.mem.indexOf(u8, name, segment) != null) return false;
    }
    if (std.mem.startsWith(u8, name, "visual.") or
        std.mem.startsWith(u8, name, "mtp.") or
        std.mem.startsWith(u8, name, "vit.") or
        std.mem.startsWith(u8, name, "vision_tower.") or
        std.mem.startsWith(u8, name, "dfly_layers."))
    {
        return false;
    }
    if (std.mem.indexOf(u8, name, ".ple.") != null) return false;
    if (std.mem.indexOf(u8, name, ".in_proj_a") != null) return false;
    if (std.mem.indexOf(u8, name, ".in_proj_b") != null) return false;
    if (std.mem.indexOf(u8, name, "hc_attn_layer") != null) return false;
    if (std.mem.indexOf(u8, name, "hc_mlp_layer") != null) return false;
    if (std.mem.indexOf(u8, name, "attn_hc") != null) return false;
    if (std.mem.indexOf(u8, name, "ffn_hc") != null) return false;
    if (std.mem.indexOf(u8, name, "hc_head") != null) return false;
    if (std.mem.endsWith(u8, name, ".bias")) return false;
    return true;
}

fn sourceFieldIsPackedWeight(field: *const sf_shards.SourceField) bool {
    const name = field.name;
    const weight = std.mem.endsWith(u8, name, ".weight") or std.mem.endsWith(u8, name, "_weight");
    if (!weight) return false;
    return std.mem.eql(u8, field.dtype, "F8_E4M3") or
        std.mem.eql(u8, field.dtype, "I8") or
        std.mem.eql(u8, field.dtype, "U8");
}

fn sourceFieldFloating(field: *const sf_shards.SourceField) bool {
    return std.mem.eql(u8, field.dtype, "F32") or
        std.mem.eql(u8, field.dtype, "F16") or
        std.mem.eql(u8, field.dtype, "BF16");
}

fn probeReaderScale(
    reader: *const sf_shards.SourceReader,
    candidate: []const u8,
    matches: *usize,
    found: *?*const sf_shards.SourceField,
) void {
    const field = reader.getField(candidate) orelse return;
    matches.* += 1;
    if (found.* == null) found.* = field;
}

fn findSourceScaleCompanion(
    reader: *const sf_shards.SourceReader,
    weight_name: []const u8,
    matches: *usize,
) !?*const sf_shards.SourceField {
    matches.* = 0;
    var found: ?*const sf_shards.SourceField = null;
    var buf: [512]u8 = undefined;
    if (std.mem.endsWith(u8, weight_name, ".weight")) {
        const base = weight_name[0 .. weight_name.len - ".weight".len];
        const suffixes = [_][]const u8{
            ".scale", ".weight_scale", ".weight_scale_inv", ".scale_inv", ".scales",
        };
        for (suffixes) |suffix| {
            const cand = std.fmt.bufPrint(&buf, "{s}{s}", .{ base, suffix }) catch return error.NameTooLong;
            probeReaderScale(reader, cand, matches, &found);
        }
    } else if (std.mem.endsWith(u8, weight_name, "_weight")) {
        const base = weight_name[0 .. weight_name.len - "_weight".len];
        const cand1 = std.fmt.bufPrint(&buf, "{s}_scale", .{weight_name}) catch return error.NameTooLong;
        probeReaderScale(reader, cand1, matches, &found);
        const cand2 = std.fmt.bufPrint(&buf, "{s}.scale", .{base}) catch return error.NameTooLong;
        probeReaderScale(reader, cand2, matches, &found);
        const cand3 = std.fmt.bufPrint(&buf, "{s}.weight_scale", .{base}) catch return error.NameTooLong;
        probeReaderScale(reader, cand3, matches, &found);
        const cand4 = std.fmt.bufPrint(&buf, "{s}_scale_inv", .{weight_name}) catch return error.NameTooLong;
        probeReaderScale(reader, cand4, matches, &found);
        const cand5 = std.fmt.bufPrint(&buf, "{s}.weight_scale_inv", .{base}) catch return error.NameTooLong;
        probeReaderScale(reader, cand5, matches, &found);
    }
    return found;
}

const SourceDecodedMatrix = struct {
    rows: usize,
    cols: usize,
    data: []f32,
};

fn decodeMxSourceFields(
    allocator: std.mem.Allocator,
    weight: *const sf_shards.SourceField,
    weight_data: []const u8,
    scale: *const sf_shards.SourceField,
    scale_data: []const u8,
) !SourceDecodedMatrix {
    if (weight.shape.len != 2) return error.InvalidMatrixShape;
    const scale_ok = std.mem.eql(u8, scale.dtype, "U8") or
        std.mem.eql(u8, scale.dtype, "I8") or
        std.mem.eql(u8, scale.dtype, "F8_E8M0");
    if (!scale_ok) return error.UnsupportedSourceDType;
    if (std.mem.eql(u8, weight.dtype, "F8_E4M3")) {
        const rows = weight.shape[0];
        const cols = weight.shape[1];
        const total = std.math.mul(usize, rows, cols) catch return error.ShapeOverflow;
        const out = try allocator.alloc(f32, total);
        errdefer allocator.free(out);
        mx_decode.decodeMxfp8(out, weight_data, scale_data, weight.shape, scale.shape) catch |err| switch (err) {
            error.InvalidShape => return error.MxInvalidShape,
            error.InvalidScale => return error.MxInvalidScale,
            error.NaNScale => return error.MxNaNScale,
        };
        return .{ .rows = rows, .cols = cols, .data = out };
    }
    if (std.mem.eql(u8, weight.dtype, "I8") or std.mem.eql(u8, weight.dtype, "U8")) {
        const rows = weight.shape[0];
        const packed_cols = weight.shape[1];
        const cols = std.math.mul(usize, packed_cols, 2) catch return error.ShapeOverflow;
        const total = std.math.mul(usize, rows, cols) catch return error.ShapeOverflow;
        const out = try allocator.alloc(f32, total);
        errdefer allocator.free(out);
        mx_decode.decodeMxfp4(out, weight_data, scale_data, weight.shape, scale.shape) catch |err| switch (err) {
            error.InvalidShape => return error.MxInvalidShape,
            error.InvalidScale => return error.MxInvalidScale,
            error.NaNScale => return error.MxNaNScale,
        };
        return .{ .rows = rows, .cols = cols, .data = out };
    }
    return error.UnsupportedSourceDType;
}

fn sourceFieldPackedLogicalShape(field: *const sf_shards.SourceField) !?[2]usize {
    if (field.shape.len != 2) return error.InvalidMatrixShape;
    if (std.mem.eql(u8, field.dtype, "F8_E4M3")) {
        return .{ field.shape[0], field.shape[1] };
    }
    if (std.mem.eql(u8, field.dtype, "I8") or std.mem.eql(u8, field.dtype, "U8")) {
        const cols = std.math.mul(usize, field.shape[1], 2) catch return error.ShapeOverflow;
        return .{ field.shape[0], cols };
    }
    return null;
}

fn sourceFieldToF32(
    allocator: std.mem.Allocator,
    field: *const sf_shards.SourceField,
    data: []const u8,
) ![]f32 {
    if (field.shape.len != 2) return error.InvalidMatrixShape;
    const total = std.math.mul(usize, field.shape[0], field.shape[1]) catch return error.ShapeOverflow;
    const out = try allocator.alloc(f32, total);
    errdefer allocator.free(out);
    if (std.mem.eql(u8, field.dtype, "F32")) {
        if (data.len != total * 4) return error.InvalidTensorSize;
        for (0..total) |i| {
            out[i] = @bitCast(std.mem.readInt(u32, data[i * 4 ..][0..4], .little));
        }
    } else if (std.mem.eql(u8, field.dtype, "F16")) {
        if (data.len != total * 2) return error.InvalidTensorSize;
        for (0..total) |i| {
            const bits = std.mem.readInt(u16, data[i * 2 ..][0..2], .little);
            out[i] = @floatCast(@as(f16, @bitCast(bits)));
        }
    } else if (std.mem.eql(u8, field.dtype, "BF16")) {
        if (data.len != total * 2) return error.InvalidTensorSize;
        for (0..total) |i| {
            const bits = std.mem.readInt(u16, data[i * 2 ..][0..2], .little);
            out[i] = @bitCast(@as(u32, bits) << 16);
        }
    } else {
        return error.UnsupportedSourceDType;
    }
    return out;
}

pub const ExpertMatrixLocator = struct {
    layer: usize,
    expert: usize,
    proj: dsv.Projection,
};

pub const SourceMatrix = struct {
    name: []const u8,
    rows: usize,
    cols: usize,
    binding: *const dsv.MatrixBinding,
    expert: ?ExpertMatrixLocator = null,
    format: dsv.QuantFormat,
    role: dsv.TensorRole,

    pub fn roleAllowsQuantization(self: SourceMatrix) bool {
        return switch (self.role) {
            .router, .embedding, .head, .norm, .engram, .vision, .aligner, .mtp => false,
            .routed_expert, .shared_expert, .attention, .other => true,
        };
    }
};

fn findExpertsSegmentEnd(name: []const u8) ?usize {
    var start: usize = 0;
    while (start < name.len) {
        const dot = std.mem.indexOfScalarPos(u8, name, start, '.') orelse name.len;
        if (std.mem.eql(u8, name[start..dot], "experts")) return dot;
        start = if (dot < name.len) dot + 1 else name.len;
    }
    return null;
}

fn expertLogicalName(
    a: std.mem.Allocator,
    binding: *const dsv.MatrixBinding,
    expert_id: usize,
    proj: dsv.Projection,
) ![]const u8 {
    const proj_name = switch (proj) {
        .w1 => "w1",
        .w2 => "w2",
        .w3 => "w3",
        else => return error.UnsupportedProjection,
    };
    if (!binding.stacked and binding.expert != null and binding.projection == proj) {
        return try a.dupe(u8, binding.weight_name);
    }
    if (findExpertsSegmentEnd(binding.weight_name)) |end| {
        return try std.fmt.allocPrint(a, "{s}.{d}.{s}.weight", .{
            binding.weight_name[0..end], expert_id, proj_name,
        });
    }
    var base = binding.weight_name;
    if (std.mem.endsWith(u8, base, ".weight")) {
        base = base[0 .. base.len - ".weight".len];
    } else if (std.mem.endsWith(u8, base, "_weight")) {
        base = base[0 .. base.len - "_weight".len];
    }
    const dot = std.mem.lastIndexOfScalar(u8, base, '.') orelse return error.UnsupportedExpertName;
    return try std.fmt.allocPrint(a, "{s}.{d}.{s}.weight", .{ base[0..dot], expert_id, proj_name });
}

pub const PackedMatrices = struct {
    allocator: std.mem.Allocator,
    source: dsv.Source,
    matrices: []SourceMatrix,

    pub fn open(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !PackedMatrices {
        var source = try dsv.Source.open(allocator, io, dir_path);
        errdefer source.deinit();
        const a = source.arena.allocator();
        var list = std.ArrayList(SourceMatrix).empty;
        for (0..source.denseCount()) |i| {
            const binding = source.denseBinding(i);
            try list.append(a, .{
                .name = binding.weight_name,
                .rows = binding.rows,
                .cols = binding.cols,
                .binding = binding,
                .format = binding.format,
                .role = binding.role,
            });
        }
        const projections = [_]dsv.Projection{ .w1, .w2, .w3 };
        for (0..source.layerCount()) |li| {
            const layer_id = source.layerIdAt(li);
            var it = try source.iterateExperts(layer_id);
            while (it.next()) |ev| {
                for (projections) |proj| {
                    const binding_index = ev.bindingIndex(proj) orelse continue;
                    const binding = source.bindingAt(binding_index);
                    var rows = binding.rows;
                    if (binding.projection == .w13 or binding.projection == .gate_up_proj) {
                        if (proj == .w1 or proj == .w3) {
                            if (binding.rows % 2 != 0) return error.InvalidFusedProjectionShape;
                            rows = binding.rows / 2;
                        }
                    }
                    const name = try expertLogicalName(a, binding, ev.expert, proj);
                    try list.append(a, .{
                        .name = name,
                        .rows = rows,
                        .cols = binding.cols,
                        .binding = binding,
                        .expert = .{ .layer = layer_id, .expert = ev.expert, .proj = proj },
                        .format = binding.format,
                        .role = binding.role,
                    });
                }
            }
        }
        const matrices = try list.toOwnedSlice(a);
        std.mem.sort(SourceMatrix, matrices, {}, struct {
            fn lt(_: void, lhs: SourceMatrix, rhs: SourceMatrix) bool {
                return std.mem.order(u8, lhs.name, rhs.name) == .lt;
            }
        }.lt);
        return .{ .allocator = allocator, .source = source, .matrices = matrices };
    }

    pub fn deinit(self: *PackedMatrices) void {
        self.source.deinit();
        self.* = undefined;
    }

    pub fn decode(
        self: *const PackedMatrices,
        matrix: SourceMatrix,
        out_allocator: std.mem.Allocator,
    ) !dsv.DenseMatrix {
        if (matrix.expert) |locator| {
            const ev = try self.source.expert(locator.layer, locator.expert);
            return ev.decode(locator.proj, out_allocator);
        }
        return self.source.decodeBinding(matrix.binding, out_allocator);
    }
};

pub const DescriptorKind = enum { parameter, buffer };

pub const ModuleTensorDescriptor = struct {
    rel_name: []const u8,
    kind: DescriptorKind = .parameter,
    persistent: bool = true,
    requires_grad: bool = false,
    shape: []const usize = &.{},
    dtype: DType = .bf16,
};

pub const MaterializedTensor = struct {
    rel_name: []u8,
    kind: DescriptorKind,
    persistent: bool,
    requires_grad: bool,
    tensor: Tensor,

    pub fn deinit(self: *MaterializedTensor, allocator: std.mem.Allocator) void {
        self.tensor.deinit();
        allocator.free(self.rel_name);
    }
};

pub const MmapEmbeddingReplacement = struct {
    module_path: []u8,
    embedding: union(enum) {
        table: MmapEmbeddingTable,
        sharded: ShardedMmapEmbeddingTable,
    },

    pub fn deinit(self: *MmapEmbeddingReplacement, allocator: std.mem.Allocator) void {
        allocator.free(self.module_path);
        switch (self.embedding) {
            .table => |*t| t.deinit(),
            .sharded => |*s| s.deinit(),
        }
    }
};

pub const MaterializeOptions = struct {
    target_dtype: ?DType = null,
    mmap_patterns: []const []const u8 = &DEFAULT_MMAP_PATTERNS,
};

pub const MaterializedModule = struct {
    allocator: std.mem.Allocator,
    items: []MaterializedTensor,
    mmap_embeddings: []MmapEmbeddingReplacement,
    released: bool = false,

    pub fn deinit(self: *MaterializedModule) void {
        if (self.released) return;
        for (self.items) |*item| item.deinit(self.allocator);
        self.allocator.free(self.items);
        for (self.mmap_embeddings) |*rep| rep.deinit(self.allocator);
        self.allocator.free(self.mmap_embeddings);
        self.released = true;
    }

    pub fn releaseToMeta(self: *MaterializedModule) void {
        if (self.released) return;
        for (self.items) |*item| item.deinit(self.allocator);
        self.allocator.free(self.items);
        for (self.mmap_embeddings) |*rep| rep.deinit(self.allocator);
        self.allocator.free(self.mmap_embeddings);
        self.items = &.{};
        self.mmap_embeddings = &.{};
        self.released = true;
    }

    pub fn find(self: *const MaterializedModule, rel_name: []const u8) ?*const MaterializedTensor {
        for (self.items) |*item| {
            if (std.mem.eql(u8, item.rel_name, rel_name)) return item;
        }
        return null;
    }
};

fn rpartitionDot(name: []const u8) struct { parent: []const u8, attr: []const u8, has_parent: bool } {
    if (std.mem.lastIndexOfScalar(u8, name, '.')) |idx| {
        return .{ .parent = name[0..idx], .attr = name[idx + 1 ..], .has_parent = idx > 0 };
    }
    return .{ .parent = "", .attr = name, .has_parent = false };
}

pub fn materializeModule(
    checkpoint: *Checkpoint,
    allocator: std.mem.Allocator,
    module_prefix: []const u8,
    descriptors: []const ModuleTensorDescriptor,
    options: MaterializeOptions,
) !MaterializedModule {
    var patterns = std.ArrayList(Regex).empty;
    defer {
        for (patterns.items) |*r| r.deinit();
        patterns.deinit(allocator);
    }
    for (options.mmap_patterns) |pat| {
        try patterns.append(allocator, try Regex.compile(allocator, pat));
    }

    var items = std.ArrayList(MaterializedTensor).empty;
    errdefer {
        for (items.items) |*it| it.deinit(allocator);
        items.deinit(allocator);
    }
    var replacements = std.ArrayList(MmapEmbeddingReplacement).empty;
    errdefer {
        for (replacements.items) |*rep| rep.deinit(allocator);
        replacements.deinit(allocator);
    }

    for (descriptors) |desc| {
        const parent = rpartitionDot(desc.rel_name);
        const full_name = if (module_prefix.len == 0)
            try allocator.dupe(u8, desc.rel_name)
        else
            try std.fmt.allocPrint(allocator, "{s}.{s}", .{ module_prefix, desc.rel_name });
        defer allocator.free(full_name);

        const maybe_key = try checkpoint.resolveKey(full_name);
        if (maybe_key == null) {
            if (desc.kind == .parameter and std.mem.eql(u8, parent.attr, "weight") and parent.has_parent) {
                if (try checkpoint.maybeBuildShardedMmap(allocator, full_name, options.target_dtype)) |sharded| {
                    try replacements.append(allocator, .{
                        .module_path = try allocator.dupe(u8, parent.parent),
                        .embedding = .{ .sharded = sharded },
                    });
                    continue;
                }
            }
            if (desc.kind == .parameter and
                (std.mem.eql(u8, desc.rel_name, "lm_head.weight") or std.mem.endsWith(u8, desc.rel_name, ".lm_head.weight")))
            {
                const tied_keys = [_][]const u8{ "model.embed_tokens.weight", "model.language_model.embed_tokens.weight" };
                var loaded_tied = false;
                for (tied_keys) |tk| {
                    if (checkpoint.weight_map.contains(tk)) {
                        var raw = try checkpoint.loadTensorByName(allocator, tk);
                        errdefer raw.deinit();
                        var tensor = raw;
                        if (options.target_dtype) |target| {
                            if (raw.dtype.isFloatingPoint()) {
                                const converted = try raw.toDType(allocator, target);
                                raw.deinit();
                                tensor = converted;
                            }
                        }
                        try items.append(allocator, .{
                            .rel_name = try allocator.dupe(u8, desc.rel_name),
                            .kind = .parameter,
                            .persistent = desc.persistent,
                            .requires_grad = false,
                            .tensor = tensor,
                        });
                        loaded_tied = true;
                        break;
                    }
                }
                if (loaded_tied) continue;
            }
            if (desc.kind == .buffer) {
                const tensor = try Tensor.initZero(allocator, desc.dtype, desc.shape);
                errdefer {
                    var tmp = tensor;
                    tmp.deinit();
                }
                try items.append(allocator, .{
                    .rel_name = try allocator.dupe(u8, desc.rel_name),
                    .kind = .buffer,
                    .persistent = desc.persistent,
                    .requires_grad = false,
                    .tensor = tensor,
                });
            }
            continue;
        }

        const ckpt_key = maybe_key.?;
        var raw = try checkpoint.loadTensorByName(allocator, ckpt_key);
        errdefer raw.deinit();

        var is_mmap = false;
        if (std.mem.eql(u8, parent.attr, "weight") and parent.has_parent) {
            for (patterns.items) |*rx| {
                if (rx.search(full_name) or rx.search(ckpt_key)) {
                    is_mmap = true;
                    break;
                }
            }
        }
        if (is_mmap) {
            var scale: ?Tensor = null;
            if (raw.dtype == .i8) {
                const base_no_weight = ckpt_key[0 .. ckpt_key.len - ".weight".len];
                const skey_alloc = try std.fmt.allocPrint(allocator, "{s}.weight_scale_inv", .{base_no_weight});
                defer allocator.free(skey_alloc);
                var scale_key: ?[]const u8 = null;
                if ((try checkpoint.resolveKey(skey_alloc)) orelse if (checkpoint.weight_map.getKey(skey_alloc)) |k| k else null) |sk| scale_key = sk;
                if (scale_key) |sk| {
                    scale = try checkpoint.loadTensorByName(allocator, sk);
                }
            }
            const table = MmapEmbeddingTable{
                .allocator = allocator,
                .table = raw,
                .scale = scale,
                .out_dtype = options.target_dtype orelse .bf16,
                .weight_name = try allocator.dupe(u8, ckpt_key),
            };
            try replacements.append(allocator, .{
                .module_path = try allocator.dupe(u8, parent.parent),
                .embedding = .{ .table = table },
            });
            continue;
        }

        var tensor = raw;
        if (options.target_dtype) |target| {
            if (raw.dtype.isFloatingPoint()) {
                tensor = try raw.toDType(allocator, target);
                raw.deinit();
            }
        }
        try items.append(allocator, .{
            .rel_name = try allocator.dupe(u8, desc.rel_name),
            .kind = desc.kind,
            .persistent = desc.persistent,
            .requires_grad = false,
            .tensor = tensor,
        });
    }

    return .{
        .allocator = allocator,
        .items = try items.toOwnedSlice(allocator),
        .mmap_embeddings = try replacements.toOwnedSlice(allocator),
        .released = false,
    };
}

pub fn releaseModuleToMeta(module: *MaterializedModule) void {
    module.releaseToMeta();
}

test "safetensors loading dtype conversion and model helpers" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);

    // Build a tiny safetensors file with float32 and int8+scale tensors.
    const bytes = try testBuildSafetensors(alloc, &.{
        .{ .name = "model.embed_tokens.weight", .dtype = .f32, .shape = &.{ 2, 4 }, .values = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
        .{ .name = "model.layers.0.mlp.experts.w13_weight", .dtype = .f16, .shape = &.{ 1, 4 }, .values = &.{ 0.5, 1.0, 1.5, 2.0 } },
        .{ .name = "scale.weight", .dtype = .i8, .shape = &.{ 2, 2 }, .values = &.{ 1, 2, 3, 4 } },
        .{ .name = "scale.weight_scale_inv", .dtype = .f32, .shape = &.{ 2 }, .values = &.{ 0.5, 2.0 } },
    });
    defer alloc.free(bytes);
    var sf = try SafetensorsFile.openBytes(alloc, io, bytes);
    defer sf.deinit();
    const e = sf.entry("model.embed_tokens.weight").?;
    try std.testing.expectEqual(DType.f32, e.dtype);
    var t = try sf.loadTensor(alloc, "model.embed_tokens.weight");
    defer t.deinit();
    const f32s = t.asF32().?;
    try std.testing.expectEqual(@as(f32, 8), f32s[7]);
    var t16 = try sf.loadTensor(alloc, "model.layers.0.mlp.experts.w13_weight");
    defer t16.deinit();
    const f16v = try t16.toF16Alloc(alloc);
    defer alloc.free(f16v);
    try std.testing.expectEqual(@as(f16, 2.0), f16v[3]);
    const t32 = try t16.toF32Alloc(alloc);
    defer alloc.free(t32);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), t32[2], 1e-6);

    // Sharded mmap table and int8 scale gather.
    const raw = try sf.loadTensor(alloc, "scale.weight");
    const sc = try sf.loadTensor(alloc, "scale.weight_scale_inv");
    var table = MmapEmbeddingTable{
        .allocator = alloc,
        .table = raw,
        .scale = sc,
        .out_dtype = .f32,
        .weight_name = try alloc.dupe(u8, "scale.weight"),
    };
    defer table.deinit();
    var gathered = try table.gather(alloc, &.{ 1, 0 }, &.{ 2 });
    defer gathered.deinit();
    try std.testing.expectEqual(@as(f32, 6.0), gathered.asF32().?[0]);
    try std.testing.expectEqual(@as(f32, 0.5), gathered.asF32().?[2]);

    // Canonical key candidates and multimodal config helpers.
    const keys = try candidateCheckpointKeys(alloc, "language_model.layers.0.mlp.gate_proj.weight", "hy_v4_flash");
    defer freeCandidateKeys(alloc, keys);
    var found_lang = false;
    for (keys) |k| {
        if (std.mem.eql(u8, k, "model.layers.0.mlp.gate_proj.weight")) found_lang = true;
    }
    try std.testing.expect(found_lang);
    try std.testing.expectEqual(ModelDType.bfloat16, try resolveModelDtype(" BF16 "));
    try std.testing.expectError(error.UnsupportedModelDtype, resolveModelDtype("int8"));
    var cfg = try parseJson(alloc, "{\"architectures\":[\"Qwen3VLForConditionalGeneration\"]}");
    defer cfg.deinit(alloc);
    try std.testing.expect(isMultimodalConfig(&cfg));
}

pub const TestTensorSpec = struct {
    name: []const u8,
    dtype: DType,
    shape: []const usize,
    values: []const f64,
};

// ---------------------------------------------------------------------------
// RunConfig, recipe parsing, canonical serialization, and preflight planning
// ---------------------------------------------------------------------------

const DEFAULT_DEVICES = [_][]const u8{"cpu"};
const LOOPED_DEFAULT_INCLUDE = "\\.mlp\\.experts\\.";

pub const RunConfig = struct {
    arena: std.heap.ArenaAllocator,
    child_allocator: std.mem.Allocator,
    src: []const u8,
    dst: []const u8,
    workdir: ?[]const u8 = null,
    cache_dir: ?[]const u8 = null,
    format_version: []const u8 = "6.2",
    mode: []const u8 = "auto",
    model_dtype: []const u8 = "auto",
    trust_remote_code: bool = false,
    dense_dtype: []const u8 = "preserve",
    hardlink_untouched: bool = true,
    engram_quant: []const u8 = "none",
    moe_layout: []const u8 = "auto",
    expert_min_tokens: i64 = 128,
    max_shard_mb: i64 = 4096,
    shard_bytes: ?usize = null,
    target_bpw: f64 = 3.5,
    bpw_map: ?[]const u8 = null,
    codebook: []const u8 = "u24_trellis",
    bits: ?[]const u8 = null,
    smooth: f64 = 0.0,
    damp: f64 = 0.01,
    act_order: bool = true,
    refine_passes: i64 = 2,
    post_gptq_col_scale: bool = true,
    use_sensitivity: bool = true,
    calib: ?[]const []const u8 = null,
    calib_seqs: i64 = 256,
    seq_len: i64 = 2048,
    allow_short_calib: bool = false,
    allow_nonproduction: bool = false,
    qad: bool = true,
    qad_mode: []const u8 = "auto",
    qad_layers: ?[]const u8 = null,
    qad_cleanup_encoded: bool = false,
    qad_steps: i64 = 200,
    qad_batch: i64 = 4,
    qad_val: i64 = 8,
    qad_lr_w: f64 = 0.002,
    qad_lr_p: f64 = 0.001,
    qad_lr_cb: f64 = 0.005,
    qad_train_norms: bool = false,
    qad_kl_layers: i64 = 0,
    qad_surrogate: []const u8 = "ste",
    qad_rfs_amp: f64 = 0.184,
    qad_rfs_norm: bool = true,
    final_kl: i64 = 0,
    final_batch: i64 = 2,
    final_lr_p: f64 = 0.0002,
    final_lr_cb: f64 = 0.0003,
    final_lr_cs: f64 = 0.0002,
    final_lr_norm: f64 = 0.00005,
    warmup: f64 = 0.15,
    devices: []const []const u8 = &DEFAULT_DEVICES,
    verify: bool = true,
    eval_path: ?[]const u8 = null,
    eval_seqs: i64 = 8,
    include: ?[]const u8 = null,
    exclude: []const u8 = DEFAULT_EXCLUDE,
    /// Text-only source/output mode (preset excluding engram/ngram/MTP/vision).
    text_only: bool = false,
    /// Additional regex of tensor names excluded from reading/output.
    exclude_tensors: ?[]const u8 = null,
    rot_in: i64 = 128,
    rot_out: i64 = 1,
    v62_candidates: ?[]const u8 = null,
    encode_devices: ?[]const u8 = null,
    qad_seq_len: ?i64 = null,
    plain6_include: ?[]const u8 = null,
    tier6_include: ?[]const u8 = null,
    plain8_include: ?[]const u8 = null,
    row_table_quant: []const u8 = "none",
    row_table_include: ?[]const u8 = null,
    row_table_bits: i64 = 4,
    qad_manifest: bool = false,
    qad_model: bool = false,
    qad_lr_scale: ?f64 = null,
    qad_steps_explicit: bool = false,
    qad_lr_cb_explicit: bool = false,
    seq_len_explicit: bool = false,
    eval_seqs_explicit: bool = false,
    target_bpw_explicit: bool = false,
    seed: i64 = 0,
    blk_k: ?i64 = null,
    moe_down_bpw: ?f64 = null,
    expert_protect_frac: f64 = 0.0,
    expert_protect_bpw: ?f64 = null,

    pub fn init(allocator: std.mem.Allocator, src: []const u8, dst: []const u8) !RunConfig {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const s = try a.dupe(u8, src);
        const d = try a.dupe(u8, dst);
        return .{ .arena = arena, .child_allocator = allocator, .src = s, .dst = d };
    }

    pub fn deinit(self: *RunConfig) void {
        self.arena.deinit();
        self.* = undefined;
    }

    fn dupe(self: *RunConfig, s: []const u8) ![]const u8 {
        return try self.arena.allocator().dupe(u8, s);
    }

    fn dupeOpt(self: *RunConfig, s: ?[]const u8) !?[]const u8 {
        if (s) |v| return try self.dupe(v);
        return null;
    }

    fn setStr(self: *RunConfig, s: []const u8) !void {
        self.format_version = s;
    }

    pub fn clone(self: *const RunConfig) !RunConfig {
        var arena = std.heap.ArenaAllocator.init(self.child_allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        var out = RunConfig{
            .arena = std.heap.ArenaAllocator.init(self.child_allocator),
            .child_allocator = self.child_allocator,
            .src = try a.dupe(u8, self.src),
            .dst = try a.dupe(u8, self.dst),
            .workdir = if (self.workdir) |v| try a.dupe(u8, v) else null,
            .cache_dir = if (self.cache_dir) |v| try a.dupe(u8, v) else null,
            .format_version = try a.dupe(u8, self.format_version),
            .mode = try a.dupe(u8, self.mode),
            .model_dtype = try a.dupe(u8, self.model_dtype),
            .trust_remote_code = self.trust_remote_code,
            .dense_dtype = try a.dupe(u8, self.dense_dtype),
            .hardlink_untouched = self.hardlink_untouched,
            .engram_quant = try a.dupe(u8, self.engram_quant),
            .moe_layout = try a.dupe(u8, self.moe_layout),
            .expert_min_tokens = self.expert_min_tokens,
            .max_shard_mb = self.max_shard_mb,
            .shard_bytes = self.shard_bytes,
            .target_bpw = self.target_bpw,
            .bpw_map = if (self.bpw_map) |v| try a.dupe(u8, v) else null,
            .codebook = try a.dupe(u8, self.codebook),
            .bits = if (self.bits) |v| try a.dupe(u8, v) else null,
            .smooth = self.smooth,
            .damp = self.damp,
            .act_order = self.act_order,
            .refine_passes = self.refine_passes,
            .post_gptq_col_scale = self.post_gptq_col_scale,
            .use_sensitivity = self.use_sensitivity,
            .calib = null,
            .calib_seqs = self.calib_seqs,
            .seq_len = self.seq_len,
            .allow_short_calib = self.allow_short_calib,
            .allow_nonproduction = self.allow_nonproduction,
            .qad = self.qad,
            .qad_mode = try a.dupe(u8, self.qad_mode),
            .qad_layers = if (self.qad_layers) |v| try a.dupe(u8, v) else null,
            .qad_cleanup_encoded = self.qad_cleanup_encoded,
            .qad_steps = self.qad_steps,
            .qad_batch = self.qad_batch,
            .qad_val = self.qad_val,
            .qad_lr_w = self.qad_lr_w,
            .qad_lr_p = self.qad_lr_p,
            .qad_lr_cb = self.qad_lr_cb,
            .qad_train_norms = self.qad_train_norms,
            .qad_kl_layers = self.qad_kl_layers,
            .qad_surrogate = try a.dupe(u8, self.qad_surrogate),
            .qad_rfs_amp = self.qad_rfs_amp,
            .qad_rfs_norm = self.qad_rfs_norm,
            .final_kl = self.final_kl,
            .final_batch = self.final_batch,
            .final_lr_p = self.final_lr_p,
            .final_lr_cb = self.final_lr_cb,
            .final_lr_cs = self.final_lr_cs,
            .final_lr_norm = self.final_lr_norm,
            .warmup = self.warmup,
            .devices = &.{},
            .verify = self.verify,
            .eval_path = if (self.eval_path) |v| try a.dupe(u8, v) else null,
            .eval_seqs = self.eval_seqs,
            .include = if (self.include) |v| try a.dupe(u8, v) else null,
            .exclude = try a.dupe(u8, self.exclude),
            .text_only = self.text_only,
            .exclude_tensors = if (self.exclude_tensors) |v| try a.dupe(u8, v) else null,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .v62_candidates = if (self.v62_candidates) |v| try a.dupe(u8, v) else null,
            .encode_devices = if (self.encode_devices) |v| try a.dupe(u8, v) else null,
            .qad_seq_len = self.qad_seq_len,
            .plain6_include = if (self.plain6_include) |v| try a.dupe(u8, v) else null,
            .tier6_include = if (self.tier6_include) |v| try a.dupe(u8, v) else null,
            .plain8_include = if (self.plain8_include) |v| try a.dupe(u8, v) else null,
            .row_table_quant = try a.dupe(u8, self.row_table_quant),
            .row_table_include = if (self.row_table_include) |v| try a.dupe(u8, v) else null,
            .row_table_bits = self.row_table_bits,
            .qad_manifest = self.qad_manifest,
            .qad_model = self.qad_model,
            .qad_lr_scale = self.qad_lr_scale,
            .qad_steps_explicit = self.qad_steps_explicit,
            .qad_lr_cb_explicit = self.qad_lr_cb_explicit,
            .seq_len_explicit = self.seq_len_explicit,
            .eval_seqs_explicit = self.eval_seqs_explicit,
            .target_bpw_explicit = self.target_bpw_explicit,
            .seed = self.seed,
            .blk_k = self.blk_k,
            .moe_down_bpw = self.moe_down_bpw,
            .expert_protect_frac = self.expert_protect_frac,
            .expert_protect_bpw = self.expert_protect_bpw,
        };
        if (self.calib) |list| {
            const arr = try a.alloc([]const u8, list.len);
            for (list, 0..) |p, i| arr[i] = try a.dupe(u8, p);
            out.calib = arr;
        }
        if (self.devices.len == 0) {
            out.devices = &.{};
        } else {
            const arr = try a.alloc([]const u8, self.devices.len);
            for (self.devices, 0..) |d, i| arr[i] = try a.dupe(u8, d);
            out.devices = arr;
        }
        out.arena = arena;
        return out;
    }
};

fn isAllowedConfigField(key: []const u8) bool {
    const allowed = [_][]const u8{
        "src", "dst", "workdir", "cache_dir", "format_version", "mode", "model_dtype",
        "trust_remote_code", "dense_dtype", "hardlink_untouched", "engram_quant",
        "moe_layout", "expert_min_tokens", "max_shard_mb", "shard_bytes", "target_bpw", "bpw_map",
        "codebook", "bits", "smooth", "damp", "act_order", "refine_passes",
        "post_gptq_col_scale", "use_sensitivity", "calib", "calib_seqs", "seq_len",
        "allow_short_calib", "allow_nonproduction", "qad", "qad_mode", "qad_layers",
        "qad_cleanup_encoded", "qad_steps", "qad_batch", "qad_val", "qad_lr_w",
        "qad_lr_p", "qad_lr_cb", "qad_train_norms", "qad_kl_layers", "qad_surrogate",
        "qad_rfs_amp", "qad_rfs_norm", "final_kl", "final_batch", "final_lr_p",
        "final_lr_cb", "final_lr_cs", "final_lr_norm", "warmup", "devices", "verify",
        "eval_path", "eval_seqs", "include", "exclude", "text_only", "exclude_tensors", "rot_in", "rot_out",
        "v62_candidates", "encode_devices", "qad_seq_len",
        "plain6_include", "tier6_include", "plain8_include", "row_table_quant",
        "row_table_include", "row_table_bits", "qad_manifest", "blk_k", "moe_down_bpw",
        "expert_protect_frac", "expert_protect_bpw",
        "qad_model", "qad_lr_scale", "seed",
    };
    for (allowed) |field| {
        if (std.mem.eql(u8, key, field)) return true;
    }
    return false;
}

const ConfigSource = struct {
    config: *const JsonObject,
    overrides: ?*const JsonObject,

    fn get(self: ConfigSource, key: []const u8) ?*const JsonValue {
        if (self.overrides) |ov| {
            if (ov.getPtr(key)) |v| return v;
        }
        return self.config.getPtr(key);
    }
};

fn cfgExpectString(v: *const JsonValue) ![]const u8 {
    return v.asString() orelse error.InvalidRecipeType;
}

fn cfgExpectBool(v: *const JsonValue) !bool {
    return v.asBool() orelse error.InvalidRecipeType;
}

fn cfgExpectInt(v: *const JsonValue) !i64 {
    return v.asInteger() orelse error.InvalidRecipeType;
}

fn cfgExpectFloat(v: *const JsonValue) !f64 {
    const f = switch (v.*) {
        .integer => |i| @as(f64, @floatFromInt(i)),
        .float => |x| x,
        else => return error.InvalidRecipeType,
    };
    if (!std.math.isFinite(f)) return error.InvalidRecipeValue;
    return f;
}

fn configSetOptString(rc: *RunConfig, slot: *?[]const u8, v: *const JsonValue) !void {
    if (v.* == .null) {
        slot.* = null;
    } else {
        slot.* = try rc.dupe(try cfgExpectString(v));
    }
}

pub fn configFromDict(allocator: std.mem.Allocator, document: *const JsonValue, overrides: ?*const JsonObject) !RunConfig {
    if (document.* != .object) return error.InvalidRecipeDocument;
    const doc = &document.object;
    if (document.get("schema_version")) |sv| {
        const i = sv.asInteger() orelse return error.InvalidRecipeDocument;
        if (i != SCHEMA_VERSION) return error.InvalidRecipeDocument;
    } else return error.InvalidRecipeDocument;
    {
        var it = doc.iterator();
        while (it.next()) |e| {
            const k = e.key_ptr.*;
            if (!std.mem.eql(u8, k, "schema_version") and !std.mem.eql(u8, k, "config")) return error.InvalidRecipeDocument;
        }
    }
    const config_val = document.get("config") orelse return error.InvalidRecipeDocument;
    const config_obj = switch (config_val.*) {
        .object => |*o| o,
        else => return error.InvalidRecipeDocument,
    };
    {
        var it = config_obj.iterator();
        while (it.next()) |e| {
            if (!isAllowedConfigField(e.key_ptr.*)) return error.UnknownRecipeSetting;
        }
    }
    if (overrides) |ov| {
        var it = ov.iterator();
        while (it.next()) |e| {
            if (!isAllowedConfigField(e.key_ptr.*)) return error.UnknownRecipeSetting;
        }
    }
    const src = ConfigSource{ .config = config_obj, .overrides = overrides };

    var rc = RunConfig{
        .arena = std.heap.ArenaAllocator.init(allocator),
        .child_allocator = allocator,
        .src = "",
        .dst = "",
    };
    rc.arena = std.heap.ArenaAllocator.init(allocator);
    errdefer rc.deinit();

    const src_val = src.get("src") orelse return error.InvalidRecipeType;
    if (src_val.* == .null) return error.InvalidRecipeType;
    rc.src = try rc.dupe(try cfgExpectString(src_val));
    const dst_val = src.get("dst") orelse return error.InvalidRecipeType;
    if (dst_val.* == .null) return error.InvalidRecipeType;
    rc.dst = try rc.dupe(try cfgExpectString(dst_val));

    if (src.get("format_version")) |fv| {
        if (fv.* == .null) return error.InvalidRecipeType;
        const raw = try cfgExpectString(fv);
        const norm = if (std.mem.eql(u8, raw, "6.3")) "6.2" else raw;
        if (!std.mem.eql(u8, norm, "5.0") and
            !std.mem.eql(u8, norm, "6.2") and
            !std.mem.eql(u8, norm, FORMAT_VERSION_HI4) and
            !std.mem.eql(u8, norm, "qad"))
        {
            return error.UnsupportedFormatVersion;
        }
        rc.format_version = try rc.dupe(norm);
    }

    if (src.get("bits")) |bv| {
        if (bv.* == .null) {
            rc.bits = null;
        } else {
            if (std.mem.eql(u8, rc.format_version, FORMAT_VERSION_HI4)) return error.BitsNotAllowed;
            const arr = bv.asArray() orelse return error.InvalidRecipeType;
            if (arr.len == 0) return error.BitsNotAllowed;
            const allowed_v6 = [_]i64{ 2, 3, 4, 6, 8 };
            const allowed_v5 = [_]i64{ 2, 3, 4, 8 };
            const is_v6 = !std.mem.eql(u8, rc.format_version, "5.0");
            const allowed: []const i64 = if (is_v6) &allowed_v6 else &allowed_v5;
            const out = try rc.arena.allocator().alloc(u8, arr.len);
            for (arr, 0..) |item, i| {
                const iv = item.asInteger() orelse return error.BitsNotAllowed;
                var ok = false;
                for (allowed) |a| {
                    if (iv == a) ok = true;
                }
                if (!ok) return error.BitsNotAllowed;
                out[i] = @intCast(iv);
            }
            rc.bits = out;
        }
    }

    if (src.get("workdir")) |v| try configSetOptString(&rc, &rc.workdir, v);
    if (src.get("cache_dir")) |v| try configSetOptString(&rc, &rc.cache_dir, v);
    if (src.get("mode")) |v| rc.mode = try rc.dupe(try cfgExpectString(v));
    if (src.get("model_dtype")) |v| rc.model_dtype = try rc.dupe(try cfgExpectString(v));
    if (src.get("trust_remote_code")) |v| rc.trust_remote_code = try cfgExpectBool(v);
    if (src.get("dense_dtype")) |v| rc.dense_dtype = try rc.dupe(try cfgExpectString(v));
    if (src.get("hardlink_untouched")) |v| rc.hardlink_untouched = try cfgExpectBool(v);
    if (src.get("engram_quant")) |v| rc.engram_quant = try rc.dupe(try cfgExpectString(v));
    if (src.get("moe_layout")) |v| rc.moe_layout = try rc.dupe(try cfgExpectString(v));
    if (src.get("expert_min_tokens")) |v| rc.expert_min_tokens = try cfgExpectInt(v);
    if (src.get("max_shard_mb")) |v| rc.max_shard_mb = try cfgExpectInt(v);
    if (src.get("shard_bytes")) |v| {
        if (v.* == .null) {
            rc.shard_bytes = null;
        } else {
            const iv = try cfgExpectInt(v);
            if (iv <= 0 or iv > std.math.maxInt(usize)) return error.InvalidConfig;
            rc.shard_bytes = @intCast(iv);
        }
    }
    if (src.get("target_bpw")) |v| {
        rc.target_bpw = try cfgExpectFloat(v);
        rc.target_bpw_explicit = true;
    }
    if (src.get("bpw_map")) |v| try configSetOptString(&rc, &rc.bpw_map, v);
    if (src.get("codebook")) |v| rc.codebook = try rc.dupe(try cfgExpectString(v));
    if (src.get("smooth")) |v| rc.smooth = try cfgExpectFloat(v);
    if (src.get("damp")) |v| rc.damp = try cfgExpectFloat(v);
    if (src.get("act_order")) |v| rc.act_order = try cfgExpectBool(v);
    if (src.get("refine_passes")) |v| rc.refine_passes = try cfgExpectInt(v);
    if (src.get("post_gptq_col_scale")) |v| rc.post_gptq_col_scale = try cfgExpectBool(v);
    if (src.get("use_sensitivity")) |v| rc.use_sensitivity = try cfgExpectBool(v);

    if (src.get("calib")) |cv| {
        if (cv.* == .null) {
            rc.calib = null;
        } else if (cv.* == .string) {
            const list = try rc.arena.allocator().alloc([]const u8, 1);
            list[0] = try rc.dupe(cv.string);
            rc.calib = list;
        } else if (cv.asArray()) |arr| {
            const list = try rc.arena.allocator().alloc([]const u8, arr.len);
            for (arr, 0..) |item, i| list[i] = try rc.dupe(try cfgExpectString(&item));
            rc.calib = list;
        } else return error.InvalidRecipeType;
    }
    if (src.get("calib_seqs")) |v| rc.calib_seqs = try cfgExpectInt(v);
    if (src.get("seq_len")) |v| {
        rc.seq_len = try cfgExpectInt(v);
        rc.seq_len_explicit = true;
    }
    if (src.get("allow_short_calib")) |v| rc.allow_short_calib = try cfgExpectBool(v);
    if (src.get("allow_nonproduction")) |v| rc.allow_nonproduction = try cfgExpectBool(v);
    if (src.get("qad")) |v| rc.qad = try cfgExpectBool(v);
    if (src.get("qad_mode")) |v| rc.qad_mode = try rc.dupe(try cfgExpectString(v));
    if (src.get("qad_layers")) |v| try configSetOptString(&rc, &rc.qad_layers, v);
    if (src.get("qad_cleanup_encoded")) |v| rc.qad_cleanup_encoded = try cfgExpectBool(v);
    if (src.get("qad_steps")) |v| {
        rc.qad_steps = try cfgExpectInt(v);
        rc.qad_steps_explicit = true;
    }
    if (src.get("qad_batch")) |v| rc.qad_batch = try cfgExpectInt(v);
    if (src.get("qad_val")) |v| rc.qad_val = try cfgExpectInt(v);
    if (src.get("qad_lr_w")) |v| rc.qad_lr_w = try cfgExpectFloat(v);
    if (src.get("qad_lr_p")) |v| rc.qad_lr_p = try cfgExpectFloat(v);
    if (src.get("qad_lr_cb")) |v| {
        rc.qad_lr_cb = try cfgExpectFloat(v);
        rc.qad_lr_cb_explicit = true;
    }
    if (src.get("qad_train_norms")) |v| rc.qad_train_norms = try cfgExpectBool(v);
    if (src.get("qad_kl_layers")) |v| rc.qad_kl_layers = try cfgExpectInt(v);
    if (src.get("qad_surrogate")) |v| rc.qad_surrogate = try rc.dupe(try cfgExpectString(v));
    if (src.get("qad_rfs_amp")) |v| rc.qad_rfs_amp = try cfgExpectFloat(v);
    if (src.get("qad_rfs_norm")) |v| rc.qad_rfs_norm = try cfgExpectBool(v);
    if (src.get("final_kl")) |v| rc.final_kl = try cfgExpectInt(v);
    if (src.get("final_batch")) |v| rc.final_batch = try cfgExpectInt(v);
    if (src.get("final_lr_p")) |v| rc.final_lr_p = try cfgExpectFloat(v);
    if (src.get("final_lr_cb")) |v| rc.final_lr_cb = try cfgExpectFloat(v);
    if (src.get("final_lr_cs")) |v| rc.final_lr_cs = try cfgExpectFloat(v);
    if (src.get("final_lr_norm")) |v| rc.final_lr_norm = try cfgExpectFloat(v);
    if (src.get("warmup")) |v| rc.warmup = try cfgExpectFloat(v);

    if (src.get("devices")) |dv| {
        const arr = dv.asArray() orelse return error.InvalidRecipeType;
        const list = try rc.arena.allocator().alloc([]const u8, arr.len);
        for (arr, 0..) |item, i| list[i] = try rc.dupe(try cfgExpectString(&item));
        rc.devices = list;
    }
    if (src.get("verify")) |v| rc.verify = try cfgExpectBool(v);
    if (src.get("eval_path")) |v| try configSetOptString(&rc, &rc.eval_path, v);
    if (src.get("eval_seqs")) |v| {
        rc.eval_seqs = try cfgExpectInt(v);
        rc.eval_seqs_explicit = true;
    }
    if (src.get("include")) |v| try configSetOptString(&rc, &rc.include, v);
    if (src.get("exclude")) |v| {
        if (v.* == .null) return error.InvalidRecipeType;
        rc.exclude = try rc.dupe(try cfgExpectString(v));
    }
    if (src.get("text_only")) |v| {
        if (v.* == .null) rc.text_only = false else rc.text_only = try cfgExpectBool(v);
    }
    if (src.get("exclude_tensors")) |v| try configSetOptString(&rc, &rc.exclude_tensors, v);
    if (src.get("rot_in")) |v| rc.rot_in = try cfgExpectInt(v);
    if (src.get("rot_out")) |v| rc.rot_out = try cfgExpectInt(v);
    if (src.get("v62_candidates")) |v| try configSetOptString(&rc, &rc.v62_candidates, v);
    if (src.get("encode_devices")) |v| try configSetOptString(&rc, &rc.encode_devices, v);
    if (src.get("qad_seq_len")) |v| {
        if (v.* == .null) rc.qad_seq_len = null else rc.qad_seq_len = try cfgExpectInt(v);
    }
    if (src.get("plain6_include")) |v| try configSetOptString(&rc, &rc.plain6_include, v);
    if (src.get("tier6_include")) |v| try configSetOptString(&rc, &rc.tier6_include, v);
    if (src.get("plain8_include")) |v| try configSetOptString(&rc, &rc.plain8_include, v);
    if (src.get("row_table_quant")) |v| rc.row_table_quant = try rc.dupe(try cfgExpectString(v));
    if (src.get("row_table_include")) |v| try configSetOptString(&rc, &rc.row_table_include, v);
    if (src.get("row_table_bits")) |v| rc.row_table_bits = try cfgExpectInt(v);
    if (src.get("qad_manifest")) |v| rc.qad_manifest = try cfgExpectBool(v);
    if (src.get("qad_model")) |v| {
        rc.qad_model = try cfgExpectBool(v);
        if (rc.qad_model) rc.format_version = "qad";
    }
    if (src.get("qad_lr_scale")) |v| {
        if (v.* == .null) rc.qad_lr_scale = null else rc.qad_lr_scale = try cfgExpectFloat(v);
    }
    if (src.get("seed")) |v| rc.seed = try cfgExpectInt(v);
    if (src.get("blk_k")) |v| {
        if (v.* == .null) rc.blk_k = null else rc.blk_k = try cfgExpectInt(v);
    }
    if (src.get("moe_down_bpw")) |v| {
        if (v.* == .null) rc.moe_down_bpw = null else rc.moe_down_bpw = try cfgExpectFloat(v);
    }
    if (src.get("expert_protect_frac")) |v| rc.expert_protect_frac = try cfgExpectFloat(v);
    if (src.get("expert_protect_bpw")) |v| {
        if (v.* == .null) rc.expert_protect_bpw = null else rc.expert_protect_bpw = try cfgExpectFloat(v);
    }
    if (rc.qad_model) rc.format_version = "qad";
    return rc;
}

fn putOptStr(allocator: std.mem.Allocator, obj: *JsonObject, key: []const u8, s: ?[]const u8) !void {
    if (s) |v| {
        try jsonObjectPutString(allocator, obj, key, v);
    } else {
        try jsonObjectPut(allocator, obj, key, .null);
    }
}

pub fn configDict(rc: *const RunConfig, allocator: std.mem.Allocator) !JsonValue {
    var obj = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = obj };
        tmp.deinit(allocator);
    }
    try jsonObjectPutString(allocator, &obj, "src", rc.src);
    try jsonObjectPutString(allocator, &obj, "dst", rc.dst);
    try putOptStr(allocator, &obj, "workdir", rc.workdir);
    try putOptStr(allocator, &obj, "cache_dir", rc.cache_dir);
    try jsonObjectPutString(allocator, &obj, "format_version", rc.format_version);
    try jsonObjectPutString(allocator, &obj, "mode", rc.mode);
    try jsonObjectPutString(allocator, &obj, "model_dtype", rc.model_dtype);
    try jsonObjectPut(allocator, &obj, "trust_remote_code", .{ .boolean = rc.trust_remote_code });
    try jsonObjectPutString(allocator, &obj, "dense_dtype", rc.dense_dtype);
    try jsonObjectPut(allocator, &obj, "hardlink_untouched", .{ .boolean = rc.hardlink_untouched });
    try jsonObjectPutString(allocator, &obj, "engram_quant", rc.engram_quant);
    try jsonObjectPutString(allocator, &obj, "moe_layout", rc.moe_layout);
    try jsonObjectPut(allocator, &obj, "expert_min_tokens", .{ .integer = rc.expert_min_tokens });
    try jsonObjectPut(allocator, &obj, "max_shard_mb", .{ .integer = rc.max_shard_mb });
    if (rc.shard_bytes) |sb| {
        try jsonObjectPut(allocator, &obj, "shard_bytes", .{ .integer = @intCast(sb) });
    }
    try jsonObjectPut(allocator, &obj, "target_bpw", .{ .float = rc.target_bpw });
    try putOptStr(allocator, &obj, "bpw_map", rc.bpw_map);
    try jsonObjectPutString(allocator, &obj, "codebook", rc.codebook);
    if (rc.bits) |bits| {
        const arr = try allocator.alloc(JsonValue, bits.len);
        for (bits, 0..) |b, i| arr[i] = .{ .integer = b };
        try jsonObjectPut(allocator, &obj, "bits", .{ .array = arr });
    } else {
        try jsonObjectPut(allocator, &obj, "bits", .null);
    }
    try jsonObjectPut(allocator, &obj, "smooth", .{ .float = rc.smooth });
    try jsonObjectPut(allocator, &obj, "damp", .{ .float = rc.damp });
    try jsonObjectPut(allocator, &obj, "act_order", .{ .boolean = rc.act_order });
    try jsonObjectPut(allocator, &obj, "refine_passes", .{ .integer = rc.refine_passes });
    try jsonObjectPut(allocator, &obj, "post_gptq_col_scale", .{ .boolean = rc.post_gptq_col_scale });
    try jsonObjectPut(allocator, &obj, "use_sensitivity", .{ .boolean = rc.use_sensitivity });
    if (rc.calib) |calib| {
        const arr = try allocator.alloc(JsonValue, calib.len);
        errdefer allocator.free(arr);
        var filled: usize = 0;
        errdefer for (arr[0..filled]) |*v| v.deinit(allocator);
        for (calib, 0..) |p, i| {
            arr[i] = try jsonString(allocator, p);
            filled += 1;
        }
        try jsonObjectPut(allocator, &obj, "calib", .{ .array = arr });
    } else {
        try jsonObjectPut(allocator, &obj, "calib", .null);
    }
    try jsonObjectPut(allocator, &obj, "calib_seqs", .{ .integer = rc.calib_seqs });
    try jsonObjectPut(allocator, &obj, "seq_len", .{ .integer = rc.seq_len });
    try jsonObjectPut(allocator, &obj, "allow_short_calib", .{ .boolean = rc.allow_short_calib });
    try jsonObjectPut(allocator, &obj, "allow_nonproduction", .{ .boolean = rc.allow_nonproduction });
    try jsonObjectPut(allocator, &obj, "qad", .{ .boolean = rc.qad });
    try jsonObjectPutString(allocator, &obj, "qad_mode", rc.qad_mode);
    try putOptStr(allocator, &obj, "qad_layers", rc.qad_layers);
    try jsonObjectPut(allocator, &obj, "qad_cleanup_encoded", .{ .boolean = rc.qad_cleanup_encoded });
    try jsonObjectPut(allocator, &obj, "qad_steps", .{ .integer = rc.qad_steps });
    try jsonObjectPut(allocator, &obj, "qad_batch", .{ .integer = rc.qad_batch });
    try jsonObjectPut(allocator, &obj, "qad_val", .{ .integer = rc.qad_val });
    try jsonObjectPut(allocator, &obj, "qad_lr_w", .{ .float = rc.qad_lr_w });
    try jsonObjectPut(allocator, &obj, "qad_lr_p", .{ .float = rc.qad_lr_p });
    try jsonObjectPut(allocator, &obj, "qad_lr_cb", .{ .float = rc.qad_lr_cb });
    try jsonObjectPut(allocator, &obj, "qad_train_norms", .{ .boolean = rc.qad_train_norms });
    try jsonObjectPut(allocator, &obj, "qad_kl_layers", .{ .integer = rc.qad_kl_layers });
    try jsonObjectPutString(allocator, &obj, "qad_surrogate", rc.qad_surrogate);
    try jsonObjectPut(allocator, &obj, "qad_rfs_amp", .{ .float = rc.qad_rfs_amp });
    try jsonObjectPut(allocator, &obj, "qad_rfs_norm", .{ .boolean = rc.qad_rfs_norm });
    try jsonObjectPut(allocator, &obj, "final_kl", .{ .integer = rc.final_kl });
    try jsonObjectPut(allocator, &obj, "final_batch", .{ .integer = rc.final_batch });
    try jsonObjectPut(allocator, &obj, "final_lr_p", .{ .float = rc.final_lr_p });
    try jsonObjectPut(allocator, &obj, "final_lr_cb", .{ .float = rc.final_lr_cb });
    try jsonObjectPut(allocator, &obj, "final_lr_cs", .{ .float = rc.final_lr_cs });
    try jsonObjectPut(allocator, &obj, "final_lr_norm", .{ .float = rc.final_lr_norm });
    try jsonObjectPut(allocator, &obj, "warmup", .{ .float = rc.warmup });
    {
        const arr = try allocator.alloc(JsonValue, rc.devices.len);
        errdefer allocator.free(arr);
        var filled: usize = 0;
        errdefer for (arr[0..filled]) |*v| v.deinit(allocator);
        for (rc.devices, 0..) |d, i| {
            arr[i] = try jsonString(allocator, d);
            filled += 1;
        }
        try jsonObjectPut(allocator, &obj, "devices", .{ .array = arr });
    }
    try jsonObjectPut(allocator, &obj, "verify", .{ .boolean = rc.verify });
    try putOptStr(allocator, &obj, "eval_path", rc.eval_path);
    try jsonObjectPut(allocator, &obj, "eval_seqs", .{ .integer = rc.eval_seqs });
    try putOptStr(allocator, &obj, "include", rc.include);
    try jsonObjectPutString(allocator, &obj, "exclude", rc.exclude);
    if (rc.text_only) try jsonObjectPut(allocator, &obj, "text_only", .{ .boolean = true });
    if (rc.exclude_tensors) |pat| try jsonObjectPutString(allocator, &obj, "exclude_tensors", pat);
    try jsonObjectPut(allocator, &obj, "rot_in", .{ .integer = rc.rot_in });
    try jsonObjectPut(allocator, &obj, "rot_out", .{ .integer = rc.rot_out });
    try putOptStr(allocator, &obj, "v62_candidates", rc.v62_candidates);
    try putOptStr(allocator, &obj, "encode_devices", rc.encode_devices);
    if (rc.qad_seq_len) |v| {
        try jsonObjectPut(allocator, &obj, "qad_seq_len", .{ .integer = v });
    } else try jsonObjectPut(allocator, &obj, "qad_seq_len", .null);
    try putOptStr(allocator, &obj, "plain6_include", rc.plain6_include);
    try putOptStr(allocator, &obj, "tier6_include", rc.tier6_include);
    try putOptStr(allocator, &obj, "plain8_include", rc.plain8_include);
    try jsonObjectPutString(allocator, &obj, "row_table_quant", rc.row_table_quant);
    try putOptStr(allocator, &obj, "row_table_include", rc.row_table_include);
    try jsonObjectPut(allocator, &obj, "row_table_bits", .{ .integer = rc.row_table_bits });
    try jsonObjectPut(allocator, &obj, "qad_manifest", .{ .boolean = rc.qad_manifest });
    if (rc.qad_model) try jsonObjectPut(allocator, &obj, "qad_model", .{ .boolean = true });
    if (rc.qad_lr_scale) |v| try jsonObjectPut(allocator, &obj, "qad_lr_scale", .{ .float = v });
    if (rc.seed != 0) try jsonObjectPut(allocator, &obj, "seed", .{ .integer = rc.seed });
    if (rc.blk_k) |v| {
        try jsonObjectPut(allocator, &obj, "blk_k", .{ .integer = v });
    } else try jsonObjectPut(allocator, &obj, "blk_k", .null);
    if (rc.moe_down_bpw) |v| {
        try jsonObjectPut(allocator, &obj, "moe_down_bpw", .{ .float = v });
    } else try jsonObjectPut(allocator, &obj, "moe_down_bpw", .null);
    try jsonObjectPut(allocator, &obj, "expert_protect_frac", .{ .float = rc.expert_protect_frac });
    if (rc.expert_protect_bpw) |v| {
        try jsonObjectPut(allocator, &obj, "expert_protect_bpw", .{ .float = v });
    } else try jsonObjectPut(allocator, &obj, "expert_protect_bpw", .null);
    return .{ .object = obj };
}

test "run config recipe parsing serialization and invalid settings" {
    const alloc = std.testing.allocator;
    var doc = try parseJson(alloc,
        "{\"schema_version\":1,\"config\":{\"src\":\"model\",\"dst\":\"out\",\"target_bpw\":3.25,\"bits\":[3,4],\"devices\":[\"cpu\"],\"qad\":true}}");
    defer doc.deinit(alloc);
    var rc = try configFromDict(alloc, &doc, null);
    defer rc.deinit();
    try std.testing.expectEqualStrings("6.2", rc.format_version);
    try std.testing.expectApproxEqAbs(@as(f64, 3.25), rc.target_bpw, 1e-12);
    try std.testing.expectEqual(@as(usize, 2), rc.bits.?.len);
    try std.testing.expectEqual(@as(usize, 1), rc.devices.len);
    var cfg = try configDict(&rc, alloc);
    defer cfg.deinit(alloc);
    try std.testing.expectEqualStrings("model", cfg.getString("src").?);
    const round = try jsonToCompactAlloc(alloc, &cfg);
    defer alloc.free(round);
    const wrapped = try std.fmt.allocPrint(alloc, "{{\"schema_version\":1,\"config\":{s}}}", .{round});
    defer alloc.free(wrapped);
    var doc2 = try parseJson(alloc, wrapped);
    defer doc2.deinit(alloc);
    var rc2 = try configFromDict(alloc, &doc2, null);
    defer rc2.deinit();
    try std.testing.expectApproxEqAbs(@as(f64, 3.25), rc2.target_bpw, 1e-12);
    // Unknown fields and invalid bits are rejected.
    var bad = try parseJson(alloc, "{\"schema_version\":1,\"config\":{\"src\":\"m\",\"dst\":\"d\",\"unexpected\":1}}");
    defer bad.deinit(alloc);
    try std.testing.expectError(error.UnknownRecipeSetting, configFromDict(alloc, &bad, null));
    var bad_bits = try parseJson(alloc, "{\"schema_version\":1,\"config\":{\"src\":\"m\",\"dst\":\"d\",\"bits\":[2,5]}}");
    defer bad_bits.deinit(alloc);
    try std.testing.expectError(error.BitsNotAllowed, configFromDict(alloc, &bad_bits, null));
}

fn testBuildSafetensors(allocator: std.mem.Allocator, specs: []const TestTensorSpec) ![]u8 {
    var header = std.ArrayList(u8).empty;
    defer header.deinit(allocator);
    try header.append(allocator, '{');
    var data = std.ArrayList(u8).empty;
    defer data.deinit(allocator);
    for (specs, 0..) |spec, i| {
        if (i > 0) try header.append(allocator, ',');
        try header.appendSlice(allocator, "\"");
        try header.appendSlice(allocator, spec.name);
        try header.appendSlice(allocator, "\":{\"dtype\":\"");
        try header.appendSlice(allocator, spec.dtype.name());
        try header.appendSlice(allocator, "\",\"shape\":[");
        for (spec.shape, 0..) |d, di| {
            if (di > 0) try header.append(allocator, ',');
            const dims_buf = try std.fmt.allocPrint(allocator, "{d}", .{d});
            defer allocator.free(dims_buf);
            try header.appendSlice(allocator, dims_buf);
        }
        try header.appendSlice(allocator, "],\"data_offsets\":[");
        const start = data.items.len;
        const n: usize = blk: {
            var num: usize = 1;
            for (spec.shape) |d| num *= d;
            break :blk num;
        };
        for (0..n) |vi| {
            const val: f32 = @floatCast(spec.values[vi]);
            switch (spec.dtype) {
                .f32 => {
                    var b: [4]u8 = undefined;
                    std.mem.writeInt(u32, &b, @bitCast(val), .little);
                    try data.appendSlice(allocator, &b);
                },
                .f16 => {
                    const h: f16 = @floatCast(val);
                    var b: [2]u8 = undefined;
                    std.mem.writeInt(u16, &b, @bitCast(h), .little);
                    try data.appendSlice(allocator, &b);
                },
                .bf16 => {
                    var b: [2]u8 = undefined;
                    std.mem.writeInt(u16, &b, f32ToBf16Bits(val), .little);
                    try data.appendSlice(allocator, &b);
                },
                .i8 => {
                    const iv: i8 = @intFromFloat(val);
                    try data.append(allocator, @bitCast(iv));
                },
                else => return error.UnsupportedDtype,
            }
        }
        const end = data.items.len;
        const offsets_buf = try std.fmt.allocPrint(allocator, "{d},{d}]}}", .{ start, end });
        defer allocator.free(offsets_buf);
        try header.appendSlice(allocator, offsets_buf);
    }
    try header.append(allocator, '}');
    const out = try allocator.alloc(u8, 8 + header.items.len + data.items.len);
    std.mem.writeInt(u64, out[0..8], @intCast(header.items.len), .little);
    @memcpy(out[8 .. 8 + header.items.len], header.items);
    @memcpy(out[8 + header.items.len ..], data.items);
    return out;
}

// ---------------------------------------------------------------------------
// Checkpoint preflight, mode resolution, calibration merge, and code plans
// ---------------------------------------------------------------------------

fn fileDigestRaw(io: std.Io, path: []const u8) ![32]u8 {
    var file = try openFileForRead(io, path);
    defer file.close(io);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [64 * 1024]u8 = undefined;
    var offset: u64 = 0;
    while (true) {
        const n = try file.readPositionalAll(io, &buf, offset);
        if (n == 0) break;
        hasher.update(buf[0..n]);
        offset += n;
        if (n < buf.len) break;
    }
    return hasher.finalResult();
}

pub const FusedExpertParts = struct {
    pre: []const u8,
    kind: []const u8,
};

pub fn fusedExpertParts(name: []const u8) ?FusedExpertParts {
    const token = "experts";
    var search_from: usize = 0;
    while (std.mem.indexOfPos(u8, name, search_from, token)) |idx| {
        search_from = idx + 1;
        if (idx > 0 and isRegexWord(name[idx - 1])) continue;
        const after = name[idx + token.len ..];
        if (after.len == 0 or after[0] != '.') continue;
        const rest = after[1..];
        const kinds = [_][]const u8{ "gate_up_proj", "down_proj" };
        for (kinds) |kind| {
            if (!std.mem.startsWith(u8, rest, kind)) continue;
            const tail = rest[kind.len..];
            if (tail.len == 0 or std.mem.eql(u8, tail, ".weight")) {
                return .{ .pre = name[0 .. idx + token.len], .kind = kind };
            }
        }
    }
    return null;
}

fn isFusedExpertTensor(
    allocator: std.mem.Allocator,
    name: []const u8,
    shape: []const usize,
    floating: bool,
    include_re: ?*const Regex,
    exclude_re: *const Regex,
) !bool {
    const parts = fusedExpertParts(name) orelse return false;
    if (shape.len != 3 or !floating) return false;
    if (shape[0] == 0 or shape[2] == 0 or shape[2] % 128 != 0) return false;
    if (std.mem.eql(u8, parts.kind, "gate_up_proj") and (shape[1] == 0 or shape[1] % 2 != 0)) return false;
    const s0 = try std.fmt.allocPrint(allocator, "{s}.0.gate_proj.weight", .{parts.pre});
    defer allocator.free(s0);
    const s1 = try std.fmt.allocPrint(allocator, "{s}.0.up_proj.weight", .{parts.pre});
    defer allocator.free(s1);
    const s2 = try std.fmt.allocPrint(allocator, "{s}.0.down_proj.weight", .{parts.pre});
    defer allocator.free(s2);
    if (include_re) |inc| {
        const direct = inc.search(name);
        const sample_ok = if (std.mem.eql(u8, parts.kind, "gate_up_proj"))
            (inc.search(s0) or inc.search(s1))
        else
            inc.search(s2);
        if (!direct and !sample_ok) return false;
    }
    if (exclude_re.search(name)) return false;
    if (std.mem.eql(u8, parts.kind, "gate_up_proj")) {
        if (exclude_re.search(s0) or exclude_re.search(s1)) return false;
    } else {
        if (exclude_re.search(s2)) return false;
    }
    return true;
}

fn fusedLogicalCount(shape: []const usize, kind: []const u8) u64 {
    if (std.mem.eql(u8, kind, "gate_up_proj")) return @as(u64, @intCast(shape[0])) * 2;
    return @intCast(shape[0]);
}

fn isEligibleV6(
    name: []const u8,
    shape: []const usize,
    floating: bool,
    include_re: ?*const Regex,
    exclude_re: *const Regex,
    hard_exclude_re: *const Regex,
    rot_in: i64,
    plain6_re: ?*const Regex,
    tier6_re: ?*const Regex,
    plain8_re: ?*const Regex,
    row_table_re: ?*const Regex,
) bool {
    if (shape.len != 2 or !std.mem.endsWith(u8, name, ".weight") or !floating) return false;
    if (shape[1] == 0 or rot_in <= 0) return false;
    const r_in: usize = @intCast(rot_in);
    if (shape[1] % r_in != 0 or shape[0] < 16 or shape[0] % 16 != 0) return false;
    if (row_table_re) |rt| {
        if (rt.search(name)) return false;
    }
    if (hard_exclude_re.search(name)) return false;
    if (include_re) |inc| {
        if (!inc.search(name)) return false;
    }
    if (plain8_re) |p8| {
        if (p8.search(name)) return true;
    }
    if (tier6_re) |t6| {
        if (t6.search(name)) return true;
    }
    if (plain6_re) |p6| {
        if (p6.search(name)) return true;
    }
    return !exclude_re.search(name);
}

fn isEligibleV5(
    name: []const u8,
    shape: []const usize,
    floating: bool,
    include_re: ?*const Regex,
    exclude_re: *const Regex,
    hard_exclude_re: *const Regex,
    rot_in: i64,
    plain8_re: ?*const Regex,
    row_table_re: ?*const Regex,
) bool {
    if (shape.len != 2 or !std.mem.endsWith(u8, name, ".weight") or !floating) return false;
    if (shape[1] == 0 or rot_in <= 0) return false;
    const r_in: usize = @intCast(rot_in);
    if (shape[1] % r_in != 0 or shape[0] < 64 or shape[0] % 64 != 0) return false;
    if (row_table_re) |rt| {
        if (rt.search(name)) return false;
    }
    if (hard_exclude_re.search(name)) return false;
    if (include_re) |inc| {
        if (!inc.search(name)) return false;
    }
    if (plain8_re) |p8| {
        if (p8.search(name)) return true;
    }
    return !exclude_re.search(name);
}

fn hi4RegexMatches(ctx: ?*anyopaque, name: []const u8) bool {
    const re: *const Regex = @ptrCast(@alignCast(ctx.?));
    return re.search(name);
}

fn hi4NamePredicate(re: ?*const Regex) ?hi4.NamePredicate {
    const ptr = re orelse return null;
    return .{ .ctx = @ptrCast(@constCast(ptr)), .func = &hi4RegexMatches };
}

fn hi4SkipNonLinearName(name: []const u8) bool {
    return std.mem.indexOf(u8, name, "embed_tokens") != null or
        std.mem.indexOf(u8, name, "lm_head") != null;
}

fn isEligibleHi4(
    name: []const u8,
    shape: []const usize,
    floating: bool,
    include_re: ?*const Regex,
    exclude_re: *const Regex,
) bool {
    if (hi4SkipNonLinearName(name)) return false;
    const meta = hi4.TensorMeta{
        .name = name,
        .rank = shape.len,
        .rows = if (shape.len >= 1) shape[0] else 0,
        .cols = if (shape.len >= 2) shape[1] else 0,
        .is_floating = floating,
    };
    return hi4.isEligibleHi4Tensor(meta, hi4NamePredicate(include_re), hi4NamePredicate(exclude_re));
}

pub const InputFacts = struct {
    eligible_tensors: u64 = 0,
    eligible_dense_tensors: u64 = 0,
    fused_expert_tensors: u64 = 0,
    fused_logical_tensors: u64 = 0,
    total_weights: u64 = 0,

    pub fn toJson(self: InputFacts, allocator: std.mem.Allocator) !JsonValue {
        var obj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = obj };
            tmp.deinit(allocator);
        }
        try jsonObjectPut(allocator, &obj, "eligible_tensors", .{ .integer = @intCast(self.eligible_tensors) });
        try jsonObjectPut(allocator, &obj, "eligible_dense_tensors", .{ .integer = @intCast(self.eligible_dense_tensors) });
        try jsonObjectPut(allocator, &obj, "fused_expert_tensors", .{ .integer = @intCast(self.fused_expert_tensors) });
        try jsonObjectPut(allocator, &obj, "fused_logical_tensors", .{ .integer = @intCast(self.fused_logical_tensors) });
        try jsonObjectPut(allocator, &obj, "total_weights", .{ .integer = @intCast(self.total_weights) });
        return .{ .object = obj };
    }
};

pub const LogSink = struct {
    context: ?*anyopaque = null,
    func: ?*const fn (?*anyopaque, []const u8) void = null,

    pub fn emit(self: LogSink, allocator: std.mem.Allocator, msg: []const u8) void {
        if (self.func) |f| {
            const copy = allocator.dupe(u8, msg) catch return;
            defer allocator.free(copy);
            f(self.context, copy);
        }
    }
};

fn logWrite(allocator: std.mem.Allocator, sink: ?LogSink, comptime fmt: []const u8, args: anytype) void {
    const s = sink orelse return;
    if (s.func == null) return;
    const msg = std.fmt.allocPrint(allocator, fmt, args) catch return;
    defer allocator.free(msg);
    s.emit(allocator, msg);
}

fn logOrWarnFinalKl(allocator: std.mem.Allocator, sink: ?LogSink, flag: []const u8) bool {
    if (sink) |s| {
        if (s.func != null) {
            var wbuf: [512]u8 = undefined;
            logWrite(allocator, s, "{s}", .{qad_eval.formatFinalKlWarning(&wbuf, flag)});
            return true;
        }
    }
    qad_eval.warnFinalKlOptIn(flag);
    return false;
}

fn optRegexPtr(opt: *?Regex) ?*const Regex {
    if (opt.* == null) return null;
    return &opt.*.?;
}

pub fn checkInputs(allocator: std.mem.Allocator, io: std.Io, rc: *const RunConfig, sink: ?LogSink) !InputFacts {
    var cp = try Checkpoint.open(allocator, io, rc.src);
    defer cp.deinit();
    if (cp.weight_map.count() == 0) return error.NoEligibleWeights;

    var include_re: ?Regex = null;
    defer if (include_re) |*r| r.deinit();
    if (rc.include) |pat| {
        if (pat.len > 0) include_re = Regex.compile(allocator, pat) catch return error.InvalidRegex;
    }
    var exclude_re = Regex.compile(allocator, rc.exclude) catch return error.InvalidRegex;
    defer exclude_re.deinit();
    var hard_v6 = Regex.compile(allocator, HARD_EXCLUDE_V6) catch return error.InvalidRegex;
    defer hard_v6.deinit();
    var hard_v5 = Regex.compile(allocator, HARD_EXCLUDE_V5) catch return error.InvalidRegex;
    defer hard_v5.deinit();

    const is_v6 = std.mem.eql(u8, rc.format_version, "6.0") or
        std.mem.eql(u8, rc.format_version, "6.1") or
        std.mem.eql(u8, rc.format_version, "6.2") or
        std.mem.eql(u8, rc.format_version, "6.3");
    const is_hi4 = std.mem.eql(u8, rc.format_version, FORMAT_VERSION_HI4);
    const is_qad = std.mem.eql(u8, rc.format_version, "qad");

    var plain6_re: ?Regex = null;
    defer if (plain6_re) |*r| r.deinit();
    if (is_v6) {
        if (rc.plain6_include) |pat| {
            if (pat.len > 0) plain6_re = Regex.compile(allocator, pat) catch return error.InvalidRegex;
        }
    }
    var tier6_re: ?Regex = null;
    defer if (tier6_re) |*r| r.deinit();
    if (is_v6) {
        if (rc.tier6_include) |pat| {
            if (pat.len > 0) tier6_re = Regex.compile(allocator, pat) catch return error.InvalidRegex;
        }
    }
    var plain8_re: ?Regex = null;
    defer if (plain8_re) |*r| r.deinit();
    if (rc.plain8_include) |pat| {
        if (pat.len > 0) plain8_re = Regex.compile(allocator, pat) catch return error.InvalidRegex;
    }
    var row_table_re: ?Regex = null;
    defer if (row_table_re) |*r| r.deinit();
    if (!std.mem.eql(u8, rc.row_table_quant, "none")) {
        const pat = rc.row_table_include orelse DEFAULT_ROW_TABLE_INCLUDE;
        row_table_re = Regex.compile(allocator, pat) catch return error.InvalidRegex;
    }
    var drop_filter = try DropFilter.compile(allocator, rc.text_only, rc.exclude_tensors);
    defer drop_filter.deinit();
    if (drop_filter.active() and !std.mem.eql(u8, rc.format_version, "6.2")) return error.TextOnlyRequiresHi2V62;

    const inc_ptr = optRegexPtr(&include_re);
    const p6_ptr = optRegexPtr(&plain6_re);
    const t6_ptr = optRegexPtr(&tier6_re);
    const p8_ptr = optRegexPtr(&plain8_re);
    const rt_ptr = optRegexPtr(&row_table_re);

    var eligible: u64 = 0;
    var fused_expert_tensors: u64 = 0;
    var fused_logical_tensors: u64 = 0;
    var total_weights: u64 = 0;

    if (drop_filter.active()) {
        var reader = try sf_shards.SourceReader.open(allocator, io, rc.src, .{
            .filter = drop_filter.nameFilter(),
        });
        defer reader.deinit();
        for (reader.fields) |*field| {
            if (!std.mem.endsWith(u8, field.name, ".weight")) continue;
            if (!filteredV6NameEligible(field.name)) continue;
            if (sourceFieldIsPackedWeight(field)) {
                const logical = (try sourceFieldPackedLogicalShape(field)) orelse continue;
                var shape = [2]usize{ logical[0], logical[1] };
                if (isEligibleV6(field.name, &shape, true, inc_ptr, &exclude_re, &hard_v6, rc.rot_in, p6_ptr, t6_ptr, p8_ptr, rt_ptr)) {
                    var matches: usize = 0;
                    const scale = try findSourceScaleCompanion(&reader, field.name, &matches);
                    if (matches == 0 or scale == null) return error.MissingScalePair;
                    if (matches > 1) return error.DuplicateScalePair;
                    eligible += 1;
                    total_weights += std.math.mul(u64, @intCast(shape[0]), @intCast(shape[1])) catch return error.ShapeOverflow;
                }
            } else if (sourceFieldFloating(field)) {
                if (isEligibleV6(field.name, field.shape, true, inc_ptr, &exclude_re, &hard_v6, rc.rot_in, p6_ptr, t6_ptr, p8_ptr, rt_ptr)) {
                    eligible += 1;
                    total_weights += std.math.mul(u64, @intCast(field.shape[0]), @intCast(field.shape[1])) catch return error.ShapeOverflow;
                }
            }
        }
    } else if (try checkpointLooksPacked(allocator, &cp)) {
        if (!is_v6) return error.UnsupportedPackedSourceFormat;
        var packed_mats = try PackedMatrices.open(allocator, io, rc.src);
        defer packed_mats.deinit();
        for (packed_mats.matrices) |matrix| {
            if (!matrix.roleAllowsQuantization()) continue;
            const shape = [2]usize{ matrix.rows, matrix.cols };
            if (isEligibleV6(matrix.name, &shape, true, inc_ptr, &exclude_re, &hard_v6, rc.rot_in, p6_ptr, t6_ptr, p8_ptr, rt_ptr)) {
                eligible += 1;
                total_weights += std.math.mul(u64, @intCast(matrix.rows), @intCast(matrix.cols)) catch return error.ShapeOverflow;
            }
        }
    } else {
        const shard_names = try cp.shardNames(allocator);
        defer {
            for (shard_names) |n| allocator.free(n);
            allocator.free(shard_names);
        }
        for (shard_names) |shard| {
            const handle = try cp.getHandle(shard);
            var eit = handle.entries.iterator();
            while (eit.next()) |entry| {
                const name = entry.key_ptr.*;
                const meta = entry.value_ptr.*;
                const shape = meta.shape;
                const floating = meta.dtype.isModelFloatEligible();
                if (is_qad) {
                    if (std.mem.endsWith(u8, name, ".hi2v6_codes")) {
                        eligible += 1;
                        if (shape.len > 0) {
                            total_weights += @intCast(shape[0]);
                        }
                    }
                    continue;
                }
                if (is_hi4) {
                    if (isEligibleHi4(name, shape, floating, inc_ptr, &exclude_re)) {
                        eligible += 1;
                        total_weights += std.math.mul(u64, @intCast(shape[0]), @intCast(shape[1])) catch return error.ShapeOverflow;
                    }
                } else if (try isFusedExpertTensor(allocator, name, shape, floating, inc_ptr, &exclude_re)) {
                    fused_expert_tensors += 1;
                    const parts = fusedExpertParts(name).?;
                    fused_logical_tensors += fusedLogicalCount(shape, parts.kind);
                    const prod = std.math.mul(u64, @intCast(shape[0]), @intCast(shape[1])) catch return error.ShapeOverflow;
                    total_weights += std.math.mul(u64, prod, @intCast(shape[2])) catch return error.ShapeOverflow;
                } else if (if (is_v6)
                    isEligibleV6(name, shape, floating, inc_ptr, &exclude_re, &hard_v6, rc.rot_in, p6_ptr, t6_ptr, p8_ptr, rt_ptr)
                else
                    isEligibleV5(name, shape, floating, inc_ptr, &exclude_re, &hard_v5, rc.rot_in, p8_ptr, rt_ptr))
                {
                    eligible += 1;
                    total_weights += std.math.mul(u64, @intCast(shape[0]), @intCast(shape[1])) catch return error.ShapeOverflow;
                }
            }
        }
    }
    const total_logical = eligible + fused_logical_tensors;
    if (total_logical == 0) return if (is_qad) error.NotQuantizedHi2V6Checkpoint else error.NoEligibleWeights;
    if (is_qad) {
        const calib_paths = rc.calib orelse return error.QadCalibrationRequired;
        if (calib_paths.len == 0) return error.QadCalibrationRequired;
        for (calib_paths) |p| {
            if (!try pathIsFile(io, allocator, p)) return error.CalibrationFileNotFound;
        }
    }

    if (rc.calib) |paths| {
        for (paths) |p| {
            if (!try pathIsFile(io, allocator, p)) return error.CalibrationFileNotFound;
        }
    }
    if (rc.eval_path) |p| {
        if (!try pathIsFile(io, allocator, p)) return error.EvaluationFileNotFound;
    }
    logWrite(allocator, sink, "preflight: {d} eligible logical weights ({d} dense + {d} fused 3-D expert tensors, {d} weights)", .{
        total_logical, eligible, fused_expert_tensors, total_weights,
    });
    return .{
        .eligible_tensors = total_logical,
        .eligible_dense_tensors = eligible,
        .fused_expert_tensors = fused_expert_tensors,
        .fused_logical_tensors = fused_logical_tensors,
        .total_weights = total_weights,
    };
}

fn extractNumExperts(config: *const JsonValue) ?i64 {
    if (config.* != .object) return null;
    const keys = [_][]const u8{ "n_routed_experts", "num_experts", "num_local_experts", "moe_num_experts" };
    var text_cfg: ?*const JsonValue = null;
    if (config.get("text_config")) |tc| {
        if (tc.* == .object) text_cfg = tc;
    }
    if (text_cfg) |tc| {
        for (keys) |k| {
            if (tc.get(k)) |v| {
                if (v.asInteger()) |iv| {
                    if (iv >= 2) return iv;
                }
            }
        }
    }
    for (keys) |k| {
        if (config.get(k)) |v| {
            if (v.asInteger()) |iv| {
                if (iv >= 2) return iv;
            }
        }
    }
    return null;
}

fn pythonDtypeBytes(dtype: DType) u64 {
    return switch (dtype) {
        .f64, .i64 => 8,
        .f32, .i32 => 4,
        .f16, .bf16, .i16 => 2,
        .f8_e4m3, .f8_e5m2, .f8_e8m0, .i8, .u8, .bool_ => 1,
        else => 1,
    };
}

pub const InspectModelInfo = struct {
    allocator: std.mem.Allocator,
    path: []u8,
    model_type: ?[]u8,
    architectures: JsonValue,
    layers: ?i64,
    hidden_size: ?i64,
    num_experts: ?i64,
    is_moe: bool,
    quantization_config: JsonValue,
    tensor_count: u64,
    shard_bytes: u64,
    parameters: u64,
    tensor_bytes: u64,
    largest_tensor_bytes: u64,
    largest_hessian_bytes_fp32: u64,

    pub fn deinit(self: *InspectModelInfo) void {
        const allocator = self.allocator;
        allocator.free(self.path);
        if (self.model_type) |mt| allocator.free(mt);
        self.architectures.deinit(allocator);
        self.quantization_config.deinit(allocator);
        self.* = undefined;
    }

    pub fn toJson(self: *const InspectModelInfo, allocator: std.mem.Allocator) !JsonValue {
        var obj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = obj };
            tmp.deinit(allocator);
        }
        try jsonObjectPut(allocator, &obj, "schema_version", .{ .integer = SCHEMA_VERSION });
        try jsonObjectPutString(allocator, &obj, "path", self.path);
        if (self.model_type) |mt| {
            try jsonObjectPutString(allocator, &obj, "model_type", mt);
        } else try jsonObjectPut(allocator, &obj, "model_type", .null);
        try jsonObjectPut(allocator, &obj, "architectures", try cloneJson(allocator, &self.architectures));
        if (self.layers) |v| {
            try jsonObjectPut(allocator, &obj, "layers", .{ .integer = v });
        } else try jsonObjectPut(allocator, &obj, "layers", .null);
        if (self.hidden_size) |v| {
            try jsonObjectPut(allocator, &obj, "hidden_size", .{ .integer = v });
        } else try jsonObjectPut(allocator, &obj, "hidden_size", .null);
        if (self.num_experts) |v| {
            try jsonObjectPut(allocator, &obj, "num_experts", .{ .integer = v });
        } else try jsonObjectPut(allocator, &obj, "num_experts", .null);
        try jsonObjectPut(allocator, &obj, "is_moe", .{ .boolean = self.is_moe });
        try jsonObjectPut(allocator, &obj, "quantization_config", try cloneJson(allocator, &self.quantization_config));
        try jsonObjectPut(allocator, &obj, "tensor_count", .{ .integer = @intCast(self.tensor_count) });
        try jsonObjectPut(allocator, &obj, "shard_bytes", .{ .integer = @intCast(self.shard_bytes) });
        try jsonObjectPut(allocator, &obj, "parameters", .{ .integer = @intCast(self.parameters) });
        try jsonObjectPut(allocator, &obj, "tensor_bytes", .{ .integer = @intCast(self.tensor_bytes) });
        try jsonObjectPut(allocator, &obj, "largest_tensor_bytes", .{ .integer = @intCast(self.largest_tensor_bytes) });
        try jsonObjectPut(allocator, &obj, "largest_hessian_bytes_fp32", .{ .integer = @intCast(self.largest_hessian_bytes_fp32) });
        var compat = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = compat };
            tmp.deinit(allocator);
        }
        try jsonObjectPutString(allocator, &compat, "metadata", "readable");
        try jsonObjectPutString(allocator, &compat, "native_runtime", "not_measured");
        try jsonObjectPutString(allocator, &compat, "model_execution", "not_measured");
        try jsonObjectPut(allocator, &obj, "compatibility", .{ .object = compat });
        return .{ .object = obj };
    }
};

pub fn inspectModel(allocator: std.mem.Allocator, io: std.Io, src_raw: []const u8) !InspectModelInfo {
    return inspectModelFiltered(allocator, io, src_raw, null);
}

fn inspectModelFiltered(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_raw: []const u8,
    drop_filter: ?*const DropFilter,
) !InspectModelInfo {
    const active_drop = if (drop_filter) |df| df.active() else false;
    const src = resolvePathAlloc(allocator, io, src_raw, true) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return error.ModelNotFound,
        else => return err,
    };
    errdefer allocator.free(src);
    var cp = try Checkpoint.open(allocator, io, src);
    defer cp.deinit();
    const cfg_path = try pathJoin(allocator, src, "config.json");
    defer allocator.free(cfg_path);
    if (!try pathIsFile(io, allocator, cfg_path)) return error.InvalidModelConfig;
    if (cp.weight_map.count() == 0) return error.NoTensors;

    var size: u64 = 0;
    var count: u64 = 0;
    var tensor_bytes: u64 = 0;
    var largest_tensor_bytes: u64 = 0;
    var largest_hessian_bytes: u64 = 0;
    var parameters: u64 = 0;

    if (active_drop) {
        var reader = try sf_shards.SourceReader.open(allocator, io, src, .{
            .filter = drop_filter.?.nameFilter(),
        });
        defer reader.deinit();
        if (reader.count() == 0) return error.NoTensors;
        for (reader.fields) |field| {
            var elements: u64 = 1;
            for (field.shape) |d| {
                elements = std.math.mul(u64, elements, @intCast(d)) catch return error.ShapeOverflow;
            }
            parameters += elements;
            const size_bytes: u64 = @intCast(field.data_len);
            tensor_bytes += size_bytes;
            if (size_bytes > largest_tensor_bytes) largest_tensor_bytes = size_bytes;
            if (field.shape.len == 2 and std.mem.endsWith(u8, field.name, ".weight")) {
                const cols: u64 = @intCast(field.shape[1]);
                const hess = cols * cols * 4;
                if (hess > largest_hessian_bytes) largest_hessian_bytes = hess;
            } else if (field.shape.len == 3 and
                (std.mem.endsWith(u8, field.name, "gate_up_proj") or std.mem.endsWith(u8, field.name, "down_proj")))
            {
                const cols: u64 = @intCast(field.shape[2]);
                const hess = cols * cols * 4;
                if (hess > largest_hessian_bytes) largest_hessian_bytes = hess;
            }
        }
        count = @intCast(reader.count());
        size = reader.stats.source_total_bytes;
    } else {
        const shard_names = try cp.shardNames(allocator);
        defer {
            for (shard_names) |n| allocator.free(n);
            allocator.free(shard_names);
        }
        for (shard_names) |shard| {
            const handle = cp.getHandle(shard) catch |err| switch (err) {
                error.MissingModelShard => return error.MissingModelShard,
                else => return err,
            };
            var mit = cp.weight_map.iterator();
            while (mit.next()) |e| {
                if (std.mem.eql(u8, e.value_ptr.*, shard)) {
                    if (handle.entry(e.key_ptr.*) == null) return error.MissingIndexedTensor;
                }
            }
            count += @intCast(handle.entries.count());
            var it = handle.entries.iterator();
            while (it.next()) |entry| {
                const key = entry.key_ptr.*;
                const meta = entry.value_ptr.*;
                var elements: u64 = 1;
                for (meta.shape) |d| {
                    elements = std.math.mul(u64, elements, @intCast(d)) catch return error.ShapeOverflow;
                }
                parameters += elements;
                const size_bytes = elements * pythonDtypeBytes(meta.dtype);
                tensor_bytes += size_bytes;
                if (size_bytes > largest_tensor_bytes) largest_tensor_bytes = size_bytes;
                if (meta.shape.len == 2 and std.mem.endsWith(u8, key, ".weight")) {
                    const cols: u64 = @intCast(meta.shape[1]);
                    const hess = cols * cols * 4;
                    if (hess > largest_hessian_bytes) largest_hessian_bytes = hess;
                } else if (meta.shape.len == 3 and
                    (std.mem.endsWith(u8, key, "gate_up_proj") or std.mem.endsWith(u8, key, "down_proj")))
                {
                    const cols: u64 = @intCast(meta.shape[2]);
                    const hess = cols * cols * 4;
                    if (hess > largest_hessian_bytes) largest_hessian_bytes = hess;
                }
            }
            size += @intCast(handle.bytes.len);
        }
    }

    const cfg = &cp.config;
    var model_type: ?[]u8 = null;
    if (cfg.get("model_type")) |mt| {
        if (mt.* == .string) model_type = try allocator.dupe(u8, mt.string);
    }
    const architectures = if (cfg.get("architectures")) |a|
        try cloneJson(allocator, a)
    else
        JsonValue{ .array = try allocator.alloc(JsonValue, 0) };
    const quant_config: JsonValue = if (cfg.get("quantization_config")) |q|
        try cloneJson(allocator, q)
    else
        .null;
    const text_cfg = if (cfg.get("text_config")) |tc|
        (if (tc.* == .object) tc else cfg)
    else
        cfg;
    const layers = if (text_cfg.get("num_hidden_layers")) |v| v.asInteger() else null;
    const hidden_size = if (text_cfg.get("hidden_size")) |v| v.asInteger() else null;
    const num_experts = extractNumExperts(cfg);
    const is_moe = num_experts != null or (model_type != null and std.mem.eql(u8, model_type.?, "hy_v4_flash"));

    return .{
        .allocator = allocator,
        .path = src,
        .model_type = model_type,
        .architectures = architectures,
        .layers = layers,
        .hidden_size = hidden_size,
        .num_experts = num_experts,
        .is_moe = is_moe,
        .quantization_config = quant_config,
        .tensor_count = count,
        .shard_bytes = size,
        .parameters = parameters,
        .tensor_bytes = tensor_bytes,
        .largest_tensor_bytes = largest_tensor_bytes,
        .largest_hessian_bytes_fp32 = largest_hessian_bytes,
    };
}

pub const ModeSelection = struct {
    mode: []const u8,
    moe_layout: []const u8,
};

pub fn resolveExecutionMode(rc: *const RunConfig, info: *const InspectModelInfo, facts: InputFacts) ModeSelection {
    var mode: []const u8 = rc.mode;
    if (std.mem.eql(u8, mode, "auto")) {
        const is_large = facts.fused_expert_tensors > 0 or
            (info.model_type != null and std.mem.eql(u8, info.model_type.?, "hy_v4_flash")) or
            info.shard_bytes >= 8 * 1024 * 1024 * 1024;
        mode = if (is_large) "streaming" else "in_memory";
    }
    var moe_layout: []const u8 = rc.moe_layout;
    if (std.mem.eql(u8, moe_layout, "auto")) {
        moe_layout = if (std.mem.eql(u8, mode, "streaming") and facts.fused_expert_tensors > 0) "stacked" else "per-expert";
    }
    return .{ .mode = mode, .moe_layout = moe_layout };
}

pub fn materializeCalib(
    allocator: std.mem.Allocator,
    io: std.Io,
    calib: ?[]const []const u8,
    workdir: []const u8,
) !?[]u8 {
    const paths = calib orelse return null;
    if (paths.len == 1) return try allocator.dupe(u8, paths[0]);
    try std.Io.Dir.cwd().createDirPath(io, workdir);
    const merged = try pathJoin(allocator, workdir, "calib_merged.txt");
    errdefer allocator.free(merged);
    var content = std.Io.Writer.Allocating.init(allocator);
    defer content.deinit();
    for (paths, 0..) |p, i| {
        if (i > 0) try content.writer.writeAll("\n\n");
        const data = try readFileAlloc(io, allocator, p, 2 * 1024 * 1024 * 1024);
        defer allocator.free(data);
        try content.writer.writeAll(data);
    }
    const bytes = try content.toOwnedSlice();
    defer allocator.free(bytes);
    try atomicWriteFile(io, merged, bytes);
    return merged;
}

pub fn minCalibTokens(is_moe: bool, qad: bool) i64 {
    if (qad) return if (is_moe) MIN_QAD_CALIB_TOKENS_MOE else MIN_QAD_CALIB_TOKENS_DENSE;
    return if (is_moe) MIN_CALIB_TOKENS_MOE else MIN_CALIB_TOKENS_DENSE;
}

pub fn validateCalibBudget(calib_tokens: i64, is_moe: bool, allow_short_calib: bool, qad: bool) !i64 {
    const required = minCalibTokens(is_moe, qad);
    if (!allow_short_calib and calib_tokens < required) return error.CalibrationBudgetTooSmall;
    return required;
}

pub fn defaultIncludeForSource(allocator: std.mem.Allocator, io: std.Io, src: []const u8) ?[]const u8 {
    const cfg_path = pathJoin(allocator, src, "config.json") catch return null;
    defer allocator.free(cfg_path);
    if (!(pathIsFile(io, allocator, cfg_path) catch return null)) return null;
    var cfg = readJsonFile(allocator, io, cfg_path, 64 * 1024 * 1024) catch return null;
    defer cfg.deinit(allocator);
    if (cfg != .object) return null;
    if (cfg.get("model_type")) |mt| {
        if (mt.* == .string and std.mem.eql(u8, mt.string, "inkling2_loop")) return LOOPED_DEFAULT_INCLUDE;
    }
    return null;
}

pub fn defaultBitsV5(target_bpw: f64) []const u8 {
    if (target_bpw >= 3.2) return &[_]u8{ 3, 4 };
    return &[_]u8{ 2, 3, 4 };
}

pub const CodePlan = struct {
    low_code: []const u8,
    high_code: []const u8,
    low_id: u8,
    high_id: u8,
    high_frac: f64,
    eff_code_bpw: f64,
};

const LadderEntry = struct {
    bpw: f64,
    name: []const u8,
    id: u8,
};

const V6_CODEC_LADDER = [_]LadderEntry{
    .{ .bpw = 1.50, .name = "u24_tri_k1p5", .id = 0 },
    .{ .bpw = 2.00, .name = "u24_tri_k2", .id = 1 },
    .{ .bpw = 2.25, .name = "u24_tri_k2p25", .id = 33 },
    .{ .bpw = 2.50, .name = "u24_tri_k2p5", .id = 2 },
    .{ .bpw = 2.75, .name = "u24_tri_f1_k2p75_d4", .id = 5 },
    .{ .bpw = 3.00, .name = "u24_tri_f1_k3_d3", .id = 6 },
    .{ .bpw = 3.25, .name = "u24_p3sum_k3p25", .id = 17 },
    .{ .bpw = 3.50, .name = "u24_p3sum_k3p5", .id = 38 },
    .{ .bpw = 3.75, .name = "u24_p3sum_k3p75", .id = 18 },
    .{ .bpw = 4.00, .name = "u24_tri_f2_k4_d2", .id = 9 },
    .{ .bpw = 4.25, .name = "u24_tri_f2_k4p25_d2", .id = 10 },
    .{ .bpw = 4.50, .name = "u24_tri_f2_k4p5_d2", .id = 34 },
    .{ .bpw = 4.75, .name = "u24_tri_f2_k4p75_d2", .id = 35 },
    .{ .bpw = 5.00, .name = "u24_p3sum_f3", .id = 24 },
    .{ .bpw = 5.25, .name = "u24_p3sum_f3_k5p25", .id = 26 },
    .{ .bpw = 6.00, .name = "u24_p3sum_f4", .id = 28 },
    .{ .bpw = 8.00, .name = "plain8", .id = 23 },
};

pub fn selectV6CodePlan(target_bpw: f64) !CodePlan {
    if (!(target_bpw >= 1.5 and target_bpw <= 8.0)) return error.InvalidConfig;
    if (target_bpw > 6.0 and target_bpw < 8.0) return error.InvalidConfig;
    if (@abs(target_bpw - 5.5) < 1e-9 or @abs(target_bpw - 5.75) < 1e-9) return error.InvalidConfig;
    const ladder: []const LadderEntry = &V6_CODEC_LADDER;
    for (ladder) |entry| {
        if (@abs(target_bpw - entry.bpw) < 1e-6) {
            return .{
                .low_code = entry.name,
                .high_code = entry.name,
                .low_id = entry.id,
                .high_id = entry.id,
                .high_frac = 0.0,
                .eff_code_bpw = entry.bpw,
            };
        }
    }
    var i: usize = 0;
    while (i + 1 < ladder.len) : (i += 1) {
        const lo = ladder[i];
        const hi = ladder[i + 1];
        if (lo.bpw < target_bpw and target_bpw < hi.bpw) {
            return .{
                .low_code = lo.name,
                .high_code = hi.name,
                .low_id = lo.id,
                .high_id = hi.id,
                .high_frac = (target_bpw - lo.bpw) / (hi.bpw - lo.bpw),
                .eff_code_bpw = target_bpw,
            };
        }
    }
    const last = ladder[ladder.len - 1];
    return .{
        .low_code = last.name,
        .high_code = last.name,
        .low_id = last.id,
        .high_id = last.id,
        .high_frac = 0.0,
        .eff_code_bpw = 8.0,
    };
}

pub const DeviceProbe = struct {
    context: ?*anyopaque = null,
    cuda_device_count: ?*const fn (?*anyopaque) usize = null,
    mps_available: ?*const fn (?*anyopaque) bool = null,
};

pub const ResolveOptions = struct {
    log: ?LogSink = null,
    check_ownership: bool = true,
    device_probe: DeviceProbe = .{},
};

pub const Progress = struct {
    io: std.Io,
    sink: ?*const fn (?*anyopaque, *const JsonValue) void = null,
    sink_ctx: ?*anyopaque = null,
    quiet: bool = false,
    jsonl: bool = false,
    started_ns: i128,

    pub fn init(io: std.Io) Progress {
        return .{
            .io = io,
            .started_ns = std.Io.Clock.awake.now(io).nanoseconds,
        };
    }

    pub fn initWithSink(
        io: std.Io,
        sink: ?*const fn (?*anyopaque, *const JsonValue) void,
        ctx: ?*anyopaque,
        quiet: bool,
        jsonl: bool,
    ) Progress {
        var p = Progress.init(io);
        p.sink = sink;
        p.sink_ctx = ctx;
        p.quiet = quiet;
        p.jsonl = jsonl;
        return p;
    }

    pub fn event(
        self: *Progress,
        allocator: std.mem.Allocator,
        phase: []const u8,
        status: []const u8,
        details: ?*const JsonObject,
    ) !JsonValue {
        var obj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = obj };
            tmp.deinit(allocator);
        }
        try jsonObjectPut(allocator, &obj, "schema_version", .{ .integer = SCHEMA_VERSION });
        try jsonObjectPutString(allocator, &obj, "phase", phase);
        try jsonObjectPutString(allocator, &obj, "status", status);
        const now_ns = std.Io.Clock.awake.now(self.io).nanoseconds;
        const elapsed = @as(f64, @floatFromInt(now_ns - self.started_ns)) / 1_000_000_000.0;
        const rounded = @round(elapsed * 1000.0) / 1000.0;
        try jsonObjectPut(allocator, &obj, "elapsed_s", .{ .float = rounded });
        if (details) |d| {
            var it = d.iterator();
            while (it.next()) |entry| {
                var val = try cloneJson(allocator, entry.value_ptr);
                errdefer val.deinit(allocator);
                try jsonObjectPut(allocator, &obj, entry.key_ptr.*, val);
            }
        }
        var item = JsonValue{ .object = obj };
        if (self.sink) |cb| cb(self.sink_ctx, &item);
        if (!self.quiet) {
            var out = std.Io.Writer.Allocating.init(allocator);
            defer out.deinit();
            if (self.jsonl) {
                const compact = try jsonToCompactAlloc(allocator, &item);
                defer allocator.free(compact);
                try out.writer.writeAll(compact);
            } else {
                try out.writer.print("{s}: {s}", .{ phase, status });
                if (details) |d| {
                    if (d.count() > 0) {
                        var det = JsonValue{ .object = d.* };
                        const compact = try jsonToCompactAlloc(allocator, &det);
                        defer allocator.free(compact);
                        try out.writer.print(" {s}", .{compact});
                    }
                }
            }
            try out.writer.writeByte('\n');
            std.Io.File.stderr().writeStreamingAll(self.io, out.written()) catch {};
        }
        return item;
    }

    pub fn log(self: *Progress, allocator: std.mem.Allocator, message: []const u8) void {
        var details = JsonObject.empty;
        defer {
            var d = JsonValue{ .object = details };
            d.deinit(allocator);
        }
        jsonObjectPutString(allocator, &details, "message", message) catch return;
        var item = self.event(allocator, "log", "message", &details) catch return;
        item.deinit(allocator);
    }
};

pub fn checkOutputPaths(
    allocator: std.mem.Allocator,
    io: std.Io,
    inputs: []const []const u8,
    outputs: []const []const u8,
) !void {
    var in_res = std.ArrayList([]u8).empty;
    defer {
        for (in_res.items) |p| allocator.free(p);
        in_res.deinit(allocator);
    }
    for (inputs) |p| {
        const r = resolvePathAlloc(allocator, io, p, false) catch return error.InvalidPath;
        errdefer allocator.free(r);
        try in_res.append(allocator, r);
    }
    var out_res = std.ArrayList([]u8).empty;
    defer {
        for (out_res.items) |p| allocator.free(p);
        out_res.deinit(allocator);
    }
    for (outputs) |p| {
        const r = resolvePathAlloc(allocator, io, p, false) catch return error.InvalidPath;
        errdefer allocator.free(r);
        try out_res.append(allocator, r);
    }
    for (out_res.items, 0..) |dest, i| {
        for (in_res.items) |src| {
            if (try pathsOverlapResolved(allocator, io, dest, src)) return error.OutputPathOverlap;
        }
        for (out_res.items[0..i]) |prev| {
            if (try pathsOverlapResolved(allocator, io, dest, prev)) return error.OutputPathOverlap;
        }
    }
}

fn sameStat(a: PathStat, b: PathStat) bool {
    return a.dev == b.dev and a.ino == b.ino;
}

fn ancestorMatches(allocator: std.mem.Allocator, io: std.Io, child: []const u8, target: PathStat) !bool {
    var probe = child;
    while (true) {
        const parent = std.fs.path.dirname(probe) orelse break;
        if (try statPath(allocator, io, parent, true)) |ps| {
            if (sameStat(ps, target)) return true;
        }
        if (std.mem.eql(u8, parent, probe)) break;
        probe = parent;
    }
    return false;
}

fn pathsOverlapResolved(allocator: std.mem.Allocator, io: std.Io, a: []const u8, b: []const u8) !bool {
    if (pathsOverlap(a, b)) return true;
    const sa = try statPath(allocator, io, a, true);
    const sb = try statPath(allocator, io, b, true);
    if (sa != null and sb != null and sameStat(sa.?, sb.?)) return true;
    if (sb) |bs| {
        if (try ancestorMatches(allocator, io, a, bs)) return true;
    }
    if (sa) |as| {
        if (try ancestorMatches(allocator, io, b, as)) return true;
    }
    return false;
}

fn requirePositive(value: f64, zero_allowed: bool) !void {
    if (!std.math.isFinite(value)) return error.InvalidConfig;
    if (value < 0.0 or (!zero_allowed and value == 0.0)) return error.InvalidConfig;
}

fn validateRegex(allocator: std.mem.Allocator, pattern: []const u8) !void {
    var re = Regex.compile(allocator, pattern) catch return error.InvalidRegex;
    re.deinit();
}

fn parseDeviceIndex(rest: []const u8) !u64 {
    if (rest.len == 0) return 0;
    if (rest[0] != ':' or rest.len == 1) return error.InvalidDevice;
    return std.fmt.parseInt(u64, rest[1..], 10) catch return error.InvalidDevice;
}

fn normalizeDevice(allocator: std.mem.Allocator, raw: []const u8, probe: DeviceProbe) ![]const u8 {
    if (std.mem.eql(u8, raw, "cpu")) return "cpu";
    if (std.mem.startsWith(u8, raw, "cpu:")) {
        const idx = try parseDeviceIndex(raw[3..]);
        return try std.fmt.allocPrint(allocator, "cpu:{d}", .{idx});
    }
    if (std.mem.eql(u8, raw, "cuda") or std.mem.startsWith(u8, raw, "cuda:")) {
        const rest = if (raw.len > 4) raw[4..] else "";
        const idx = try parseDeviceIndex(if (raw.len > 4) rest else "");
        const count = if (probe.cuda_device_count) |f| f(probe.context) else 0;
        if (idx >= count) return error.UnavailableDevice;
        return try std.fmt.allocPrint(allocator, "cuda:{d}", .{idx});
    }
    if (std.mem.eql(u8, raw, "mps") or std.mem.startsWith(u8, raw, "mps:")) {
        const rest = if (raw.len > 3) raw[3..] else "";
        _ = try parseDeviceIndex(if (raw.len > 3) rest else "");
        const available = if (probe.mps_available) |f| f(probe.context) else false;
        if (!available) return error.UnavailableDevice;
        return "mps";
    }
    return error.InvalidDevice;
}

fn pythonSuffix(name: []const u8) []const u8 {
    if (name.len == 0) return "";
    if (name[0] == '.' and std.mem.indexOfScalar(u8, name[1..], '.') == null) return "";
    const ext = std.fs.path.extension(name);
    if (ext.len <= 1) return "";
    return ext;
}

fn namesAdd(allocator: std.mem.Allocator, names: *std.StringHashMapUnmanaged(void), name: []const u8) !void {
    if (names.contains(name)) return;
    const key = try allocator.dupe(u8, name);
    errdefer allocator.free(key);
    try names.put(allocator, key, {});
}

pub fn modelFingerprint(allocator: std.mem.Allocator, io: std.Io, src: []const u8) ![64]u8 {
    return modelFingerprintFiltered(allocator, io, src, null);
}

fn modelFingerprintFiltered(
    allocator: std.mem.Allocator,
    io: std.Io,
    src: []const u8,
    drop_filter: ?*const DropFilter,
) ![64]u8 {
    const active_drop = if (drop_filter) |df| df.active() else false;
    var names = std.StringHashMapUnmanaged(void).empty;
    defer {
        var it = names.keyIterator();
        while (it.next()) |k| allocator.free(k.*);
        names.deinit(allocator);
    }
    try namesAdd(allocator, &names, "config.json");
    if (!active_drop) {
        const entries = try listDirAlloc(allocator, io, src);
        defer freeNameList(allocator, entries);
        for (entries) |entry_name| {
            if (std.mem.eql(u8, pythonSuffix(entry_name), ".safetensors")) {
                try namesAdd(allocator, &names, entry_name);
            }
        }
    }
    const index_name = "model.safetensors.index.json";
    const index_path = try pathJoin(allocator, src, index_name);
    defer allocator.free(index_path);
    var index_bytes: ?[]u8 = null;
    defer if (index_bytes) |b| allocator.free(b);
    if (try statPath(allocator, io, index_path, true)) |ist| {
        if (ist.kind != .file) return error.InvalidModelConfig;
        index_bytes = try readFileAlloc(io, allocator, index_path, 256 * 1024 * 1024);
        var idx = parseJson(allocator, index_bytes.?) catch return error.InvalidModelConfig;
        defer idx.deinit(allocator);
        if (idx != .object) return error.InvalidModelConfig;
        const wm = idx.get("weight_map") orelse return error.InvalidModelConfig;
        if (wm.* != .object) return error.InvalidModelConfig;
        try namesAdd(allocator, &names, index_name);
        var wit = wm.object.iterator();
        while (wit.next()) |e| {
            if (active_drop and drop_filter.?.excludes(e.key_ptr.*)) continue;
            const shard = e.value_ptr.asString() orelse return error.InvalidModelConfig;
            try namesAdd(allocator, &names, shard);
        }
    } else if (active_drop) {
        var reader = try sf_shards.SourceReader.open(allocator, io, src, .{
            .filter = drop_filter.?.nameFilter(),
        });
        defer reader.deinit();
        if (reader.count() > 0) try namesAdd(allocator, &names, "model.safetensors");
    }
    var keys = try allocator.alloc([]const u8, names.count());
    defer allocator.free(keys);
    var ki: usize = 0;
    var nit = names.keyIterator();
    while (nit.next()) |k| {
        keys[ki] = k.*;
        ki += 1;
    }
    std.mem.sort([]const u8, keys, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(MODEL_IDENTITY);
    const lazy_repo = envGet("HI2_LAZY_HF_REPO");
    const lazy_rev = envGet("HI2_LAZY_HF_REV") orelse "main";
    for (keys) |name| {
        var content_digest: [32]u8 = undefined;
        if (index_bytes != null and std.mem.eql(u8, name, index_name)) {
            std.crypto.hash.sha2.Sha256.hash(index_bytes.?, &content_digest, .{});
        } else {
            const file_path = try pathJoin(allocator, src, name);
            defer allocator.free(file_path);
            if (!(try pathIsFile(io, allocator, file_path)) and lazy_repo != null and lazy_repo.?.len > 0) {
                const marker = try std.fmt.allocPrint(allocator, "{s}@{s}:{s}", .{ lazy_repo.?, lazy_rev, name });
                defer allocator.free(marker);
                std.crypto.hash.sha2.Sha256.hash(marker, &content_digest, .{});
            } else {
                content_digest = fileDigestRaw(io, file_path) catch |err| switch (err) {
                    error.FileNotFound => return if (std.mem.endsWith(u8, name, ".safetensors")) error.MissingModelShard else error.ModelNotFound,
                    else => return err,
                };
            }
        }
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, @intCast(name.len), .big);
        h.update(&len_buf);
        h.update(name);
        h.update(&content_digest);
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

pub fn auxiliaryModelInputs(allocator: std.mem.Allocator, io: std.Io) !JsonValue {
    const raw = envGet("HI2_NGRAM_MMAP") orelse return .{ .array = try allocator.alloc(JsonValue, 0) };
    if (raw.len == 0) return .{ .array = try allocator.alloc(JsonValue, 0) };
    const resolved = try resolvePathAlloc(allocator, io, raw, true);
    errdefer allocator.free(resolved);
    if (!try pathIsFile(io, allocator, resolved)) return error.InvalidAuxiliaryInput;
    const digest = try fileDigestHex(allocator, io, resolved);
    var obj = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = obj };
        tmp.deinit(allocator);
    }
    try jsonObjectPutString(allocator, &obj, "role", "ngram_mmap");
    try jsonObjectPutString(allocator, &obj, "path", resolved);
    try jsonObjectPutString(allocator, &obj, "sha256", &digest);
    const arr = try allocator.alloc(JsonValue, 1);
    arr[0] = .{ .object = obj };
    return .{ .array = arr };
}

pub fn runIdentity(allocator: std.mem.Allocator, io: std.Io, rc: *const RunConfig) !JsonValue {
    var root = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = root };
        tmp.deinit(allocator);
    }
    try jsonObjectPut(allocator, &root, "config", try configDict(rc, allocator));

    var cal_obj = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = cal_obj };
        tmp.deinit(allocator);
    }
    var cal_items = std.ArrayList(JsonValue).empty;
    defer cal_items.deinit(allocator);
    if (rc.calib) |paths| {
        for (paths) |p| {
            var item = JsonObject.empty;
            errdefer {
                var tmp = JsonValue{ .object = item };
                tmp.deinit(allocator);
            }
            const resolved_p = resolvePathAlloc(allocator, io, p, false) catch null;
            if (resolved_p) |rp| {
                defer allocator.free(rp);
                try jsonObjectPutString(allocator, &item, "path", rp);
            } else try jsonObjectPutString(allocator, &item, "path", p);
            const digest = try fileDigestHex(allocator, io, p);
            try jsonObjectPutString(allocator, &item, "sha256", &digest);
            try cal_items.append(allocator, .{ .object = item });
        }
    }
    try jsonObjectPut(allocator, &cal_obj, "paths", .{ .array = try cal_items.toOwnedSlice(allocator) });
    try jsonObjectPut(allocator, &cal_obj, "ids_fingerprint", .null);
    try jsonObjectPut(allocator, &root, "calibration", .{ .object = cal_obj });

    var source = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = source };
        tmp.deinit(allocator);
    }
    try jsonObjectPutString(allocator, &source, "path", rc.src);
    var drop_filter = try DropFilter.compile(allocator, rc.text_only, rc.exclude_tensors);
    defer drop_filter.deinit();
    const fingerprint = if (drop_filter.active())
        try modelFingerprintFiltered(allocator, io, rc.src, &drop_filter)
    else
        try modelFingerprint(allocator, io, rc.src);
    try jsonObjectPutString(allocator, &source, "fingerprint", &fingerprint);
    var assets = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = assets };
        tmp.deinit(allocator);
    }
    const dir_names = try listDirAlloc(allocator, io, rc.src);
    defer freeNameList(allocator, dir_names);
    std.mem.sort([]u8, dir_names, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    for (dir_names) |name| {
        if (name.len == 0 or name[0] == '.') continue;
        if (std.mem.eql(u8, pythonSuffix(name), ".safetensors")) continue;
        const fp = try pathJoin(allocator, rc.src, name);
        defer allocator.free(fp);
        if (!try pathIsFile(io, allocator, fp)) continue;
        const digest = try fileDigestHex(allocator, io, fp);
        try jsonObjectPutString(allocator, &assets, name, &digest);
    }
    try jsonObjectPut(allocator, &source, "assets", .{ .object = assets });
    try jsonObjectPut(allocator, &source, "auxiliary_inputs", try auxiliaryModelInputs(allocator, io));
    try jsonObjectPut(allocator, &root, "source", .{ .object = source });
    try jsonObjectPut(allocator, &root, "environment", try buildEnvironment(allocator, io, &.{}));
    return .{ .object = root };
}

fn existingParent(allocator: std.mem.Allocator, io: std.Io, start: []const u8) ![]u8 {
    var probe: ?[]const u8 = start;
    while (probe) |p| {
        if (try statPath(allocator, io, p, true)) |st| {
            if (st.kind != .dir) return error.StorageUnavailable;
            return try allocator.dupe(u8, p);
        }
        const parent = std.fs.path.dirname(p) orelse break;
        if (std.mem.eql(u8, parent, p)) break;
        probe = parent;
    }
    return error.StorageUnavailable;
}

fn resourceEstimates(
    allocator: std.mem.Allocator,
    io: std.Io,
    rc: *const RunConfig,
    info: *const InspectModelInfo,
    facts: InputFacts,
) !JsonValue {
    const StorageSpec = struct { purpose: []const u8, path: []const u8 };
    const specs = [_]StorageSpec{
        .{ .purpose = "work", .path = rc.workdir.? },
        .{ .purpose = "output", .path = rc.dst },
    };
    const storage = try allocator.alloc(JsonValue, specs.len);
    var filled: usize = 0;
    errdefer {
        for (storage[0..filled]) |*v| v.deinit(allocator);
        allocator.free(storage);
    }
    for (specs) |spec| {
        const parent = try existingParent(allocator, io, spec.path);
        defer allocator.free(parent);
        std.Io.Dir.accessAbsolute(io, parent, .{ .write = true, .execute = true }) catch return error.StorageUnavailable;
        var entry = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = entry };
            tmp.deinit(allocator);
        }
        try jsonObjectPutString(allocator, &entry, "purpose", spec.purpose);
        try jsonObjectPutString(allocator, &entry, "path", spec.path);
        try jsonObjectPut(allocator, &entry, "free_bytes", .null);
        storage[filled] = .{ .object = entry };
        filled += 1;
    }

    const mode_sel = resolveExecutionMode(rc, info, facts);
    const calibrated = rc.calib != null;
    var stages = std.ArrayList(JsonValue).empty;
    defer stages.deinit(allocator);
    if (std.mem.eql(u8, mode_sel.mode, "in_memory")) {
        if (rc.use_sensitivity and calibrated) {
            try stages.append(allocator, try jsonString(allocator, "sensitivity_probe"));
        }
        if (rc.qad and calibrated and rc.final_kl > 0) {
            try stages.append(allocator, try jsonString(allocator, "final_kl"));
        }
    }
    const stages_slice = try stages.toOwnedSlice(allocator);
    errdefer {
        for (stages_slice) |*v| v.deinit(allocator);
        allocator.free(stages_slice);
    }

    var obj = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = obj };
        tmp.deinit(allocator);
    }
    try jsonObjectPutString(allocator, &obj, "scope", "metadata-derived component sizes; not simultaneous peak estimates");
    try jsonObjectPut(allocator, &obj, "source_tensor_bytes", .{ .integer = @intCast(info.tensor_bytes) });
    try jsonObjectPut(allocator, &obj, "largest_source_tensor_bytes", .{ .integer = @intCast(info.largest_tensor_bytes) });
    try jsonObjectPut(allocator, &obj, "largest_hessian_bytes_fp32", .{ .integer = @intCast(if (calibrated) info.largest_hessian_bytes_fp32 else 0) });
    try jsonObjectPut(allocator, &obj, "dense_export_bytes_fp16", .{ .integer = @intCast(info.parameters * 2) });
    try jsonObjectPut(allocator, &obj, "full_model_weights_bytes_fp32", .{ .integer = @intCast(info.parameters * 4) });
    try jsonObjectPut(allocator, &obj, "full_model_stages", .{ .array = stages_slice });
    try jsonObjectPut(allocator, &obj, "host_physical_memory_bytes", .null);
    try jsonObjectPut(allocator, &obj, "storage", .{ .array = storage });
    try jsonObjectPut(allocator, &obj, "total_runtime_s", .null);
    try jsonObjectPut(allocator, &obj, "peak_vram_bytes", .null);
    try jsonObjectPutString(allocator, &obj, "warning", "These are component sizes, not fit guarantees. Codebooks, Hessians, activations, optimizer state, and evaluation exports require additional space.");
    return .{ .object = obj };
}

pub const ResolvedConfig = struct {
    allocator: std.mem.Allocator,
    config: RunConfig,
    input_facts: InputFacts,
    checkpoint_info: InspectModelInfo,
    resource_estimates: JsonValue,
    identity: ?JsonValue,

    pub fn deinit(self: *ResolvedConfig) void {
        self.config.deinit();
        self.checkpoint_info.deinit();
        self.resource_estimates.deinit(self.allocator);
        if (self.identity) |*id| id.deinit(self.allocator);
        self.* = undefined;
    }
};

fn ownershipNeedsIdentity(
    allocator: std.mem.Allocator,
    io: std.Io,
    workdir: []const u8,
    outputs: []const []const u8,
) !bool {
    if (try statPath(allocator, io, workdir, true)) |st| {
        if (st.kind != .dir) return error.InvalidWorkdir;
        const run_path = try pathJoin(allocator, workdir, "run.json");
        defer allocator.free(run_path);
        if (try pathExists(io, allocator, run_path)) return true;
    }
    for (outputs) |output| {
        if (try statPath(allocator, io, output, true)) |st| {
            if (st.kind != .dir or !(try dirIsEmpty(allocator, io, output))) {
                const marker = try pathJoin(allocator, output, ".hi2-owner.json");
                defer allocator.free(marker);
                if (try pathIsFile(io, allocator, marker)) return true;
            }
        }
    }
    return false;
}

fn jsonObjectPtr(v: *const JsonValue) ?*const JsonObject {
    return switch (v.*) {
        .object => &v.object,
        else => null,
    };
}

pub fn resolveConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    rc_in: *const RunConfig,
    options: ResolveOptions,
) !ResolvedConfig {
    var cfg = try rc_in.clone();
    var cfg_owned = true;
    errdefer if (cfg_owned) cfg.deinit();
    const arena = cfg.arena.allocator();

    cfg.src = resolvePathAlloc(arena, io, cfg.src, false) catch return error.InvalidPath;
    cfg.dst = resolvePathAlloc(arena, io, cfg.dst, false) catch return error.InvalidPath;
    if (cfg.workdir) |w| {
        cfg.workdir = resolvePathAlloc(arena, io, w, false) catch return error.InvalidPath;
    } else {
        const joined = try std.fmt.allocPrint(arena, "{s}.work", .{cfg.dst});
        cfg.workdir = resolvePathAlloc(arena, io, joined, false) catch return error.InvalidPath;
    }
    if (cfg.cache_dir) |c| {
        cfg.cache_dir = resolvePathAlloc(arena, io, c, false) catch return error.InvalidPath;
    }
    if (cfg.eval_path) |ep| {
        cfg.eval_path = resolvePathAlloc(arena, io, ep, false) catch return error.InvalidPath;
    }
    if (cfg.calib) |paths| {
        if (paths.len == 0) return error.EmptyCalibrationList;
        const resolved_calib = try arena.alloc([]const u8, paths.len);
        for (paths, 0..) |p, i| {
            resolved_calib[i] = resolvePathAlloc(arena, io, p, false) catch return error.InvalidPath;
        }
        cfg.calib = resolved_calib;
    }

    const valid_modes = [_][]const u8{ "auto", "in_memory", "streaming" };
    var ok_mode = false;
    for (valid_modes) |m| if (std.mem.eql(u8, cfg.mode, m)) {
        ok_mode = true;
    };
    if (!ok_mode) return error.InvalidMode;
    const valid_dtypes = [_][]const u8{ "auto", "bfloat16", "float16", "float32" };
    var ok_dtype = false;
    for (valid_dtypes) |m| if (std.mem.eql(u8, cfg.model_dtype, m)) {
        ok_dtype = true;
    };
    if (!ok_dtype) return error.InvalidModelDtype;
    if (!std.mem.eql(u8, cfg.dense_dtype, "preserve") and !std.mem.eql(u8, cfg.dense_dtype, "float16")) return error.InvalidDenseDtype;
    if (!std.mem.eql(u8, cfg.engram_quant, "none") and !std.mem.eql(u8, cfg.engram_quant, "int8")) return error.InvalidEngramQuant;
    const valid_qad_modes = [_][]const u8{ "auto", "ste", "scales" };
    var ok_qad = false;
    for (valid_qad_modes) |m| if (std.mem.eql(u8, cfg.qad_mode, m)) {
        ok_qad = true;
    };
    if (!ok_qad) return error.InvalidQadMode;
    const valid_layouts = [_][]const u8{ "auto", "stacked", "per-expert" };
    var ok_layout = false;
    for (valid_layouts) |m| if (std.mem.eql(u8, cfg.moe_layout, m)) {
        ok_layout = true;
    };
    if (!ok_layout) return error.InvalidMoeLayout;
    if (cfg.expert_min_tokens < 0) return error.InvalidConfig;
    if (cfg.max_shard_mb <= 0) return error.InvalidConfig;

    if (cfg.qad_model) cfg.format_version = "qad";
    if (std.mem.eql(u8, cfg.format_version, "6.0") or std.mem.eql(u8, cfg.format_version, "6.1")) return error.UnsupportedLegacyFormat;
    if (std.mem.eql(u8, cfg.format_version, "6.3")) cfg.format_version = "6.2";
    const is_qad = std.mem.eql(u8, cfg.format_version, "qad");
    const is_v6 = std.mem.eql(u8, cfg.format_version, "6.2");
    const is_v5 = std.mem.eql(u8, cfg.format_version, FORMAT_VERSION_V5);
    const is_hi4 = std.mem.eql(u8, cfg.format_version, FORMAT_VERSION_HI4);
    if (!is_v6 and !is_v5 and !is_hi4 and !is_qad) return error.UnsupportedFormatVersion;

    if (is_v6) {
        if (std.mem.eql(u8, cfg.codebook, "gauss_lm") or std.mem.eql(u8, cfg.codebook, "gauss_lm_i8")) cfg.codebook = "u24_trellis";
        if (!std.mem.eql(u8, cfg.codebook, "u24_trellis")) return error.UnsupportedCodebook;
        if (!(cfg.target_bpw >= 1.5 and cfg.target_bpw <= 8.0)) return error.InvalidConfig;
        if (cfg.moe_down_bpw) |v| {
            if (!(v >= 1.5 and v <= 8.0)) return error.InvalidConfig;
        }
        if (!(cfg.expert_protect_frac >= 0.0 and cfg.expert_protect_frac <= 1.0)) return error.InvalidConfig;
        if (cfg.expert_protect_bpw) |v| {
            if (!(v >= 1.5 and v <= 8.0)) return error.InvalidConfig;
        }
    } else if (is_qad) {
        if (!(cfg.target_bpw >= 1.5 and cfg.target_bpw <= 8.0)) return error.InvalidConfig;
        if (!cfg.qad) return error.QadRequiredForQadModel;
        cfg.allow_short_calib = false;
        if (!cfg.qad_steps_explicit and cfg.qad_steps == 200) cfg.qad_steps = 4;
        if (!cfg.seq_len_explicit and cfg.seq_len == 2048) cfg.seq_len = 64;
        if (!cfg.eval_seqs_explicit and cfg.eval_seqs == 8) cfg.eval_seqs = 1;
        if (!cfg.target_bpw_explicit and cfg.target_bpw == 3.5) cfg.target_bpw = 2.75;
        if (!cfg.qad_lr_cb_explicit and cfg.qad_lr_cb == 0.005) cfg.qad_lr_cb = 0.01;
        if (cfg.qad_steps_explicit and cfg.qad_steps <= 0) return error.InvalidConfig;
        if (cfg.qad_lr_scale) |lr| {
            if (!std.math.isFinite(lr) or lr < 0.0) return error.InvalidConfig;
        }
        if (cfg.seed < 0) return error.InvalidConfig;
        const calib_paths = cfg.calib orelse return error.QadCalibrationRequired;
        if (calib_paths.len == 0) return error.QadCalibrationRequired;
        for (calib_paths) |path| {
            if (!hi4IsCorpusTextPath(path)) return error.QadCalibrationCorpusRequired;
        }
    } else if (is_v5) {
        if (std.mem.eql(u8, cfg.codebook, "gauss_lm") or std.mem.eql(u8, cfg.codebook, "u24_trellis")) cfg.codebook = "gauss_lm_i8";
        if (!std.mem.eql(u8, cfg.codebook, "gauss_lm_i8")) return error.UnsupportedCodebook;
        if (cfg.plain6_include != null or cfg.tier6_include != null or cfg.qad_manifest or
            cfg.blk_k != null or cfg.moe_down_bpw != null or cfg.expert_protect_frac != 0.0 or
            cfg.expert_protect_bpw != null)
        {
            return error.ConfigRequiresV62;
        }
    } else {
        if (cfg.bits != null) return error.BitsNotAllowed;
        if (!std.mem.eql(u8, cfg.codebook, "u24_trellis")) return error.UnsupportedCodebook;
        if (!(cfg.target_bpw >= 1.5 and cfg.target_bpw <= 8.0)) return error.InvalidConfig;
        if (!std.mem.eql(u8, cfg.row_table_quant, "none")) return error.UnsupportedRowTableQuantize;
        if (cfg.plain6_include != null or cfg.tier6_include != null or cfg.plain8_include != null or
            cfg.row_table_include != null or cfg.qad_manifest or cfg.blk_k != null or
            cfg.moe_down_bpw != null or cfg.expert_protect_frac != 0.0 or
            cfg.expert_protect_bpw != null or cfg.bpw_map != null or cfg.v62_candidates != null or
            cfg.smooth != 0.0)
        {
            return error.ConfigRequiresV62;
        }
        if (cfg.rot_in != 128 or cfg.rot_out != 1) return error.UnsupportedHi4Config;
        const calib_paths = cfg.calib orelse return error.Hi4CalibrationRequired;
        if (calib_paths.len == 0) return error.Hi4CalibrationRequired;
        for (calib_paths) |path| {
            if (!hi4IsCorpusTextPath(path)) return error.Hi4CalibrationCorpusRequired;
        }
    }
    if (!(cfg.rot_in == 128 or cfg.rot_in == 256 or cfg.rot_in == 512)) return error.InvalidConfig;
    if (!(cfg.rot_out == 1 or cfg.rot_out == 128)) return error.InvalidConfig;
    if (!std.mem.eql(u8, cfg.row_table_quant, "none") and
        !std.mem.eql(u8, cfg.row_table_quant, "int8row") and
        !std.mem.eql(u8, cfg.row_table_quant, "packedrow")) return error.InvalidConfig;
    if (!(cfg.row_table_bits == 2 or cfg.row_table_bits == 3 or cfg.row_table_bits == 4)) return error.InvalidConfig;
    if (is_v6) {
        if (cfg.blk_k) |v| {
            if (v < 0) return error.InvalidConfig;
            if (v != 0 and @rem(v, cfg.rot_in) != 0) return error.InvalidConfig;
        } else {
            cfg.blk_k = if (cfg.target_bpw >= 3.0) cfg.rot_in else 0;
        }
    }
    if (is_v6) {
        if (cfg.plain6_include) |p| try validateRegex(allocator, p);
        if (cfg.tier6_include) |p| try validateRegex(allocator, p);
    }
    if (cfg.plain8_include) |p| try validateRegex(allocator, p);
    if (cfg.row_table_include) |p| try validateRegex(allocator, p);

    try requirePositive(cfg.target_bpw, false);
    const allowed_bits = if (is_v6) &[_]u8{ 2, 3, 4, 6, 8 } else &[_]u8{ 2, 3, 4, 8 };
    if (cfg.bits) |bits| {
        if (bits.len == 0) return error.BitsNotAllowed;
        for (bits) |b| {
            var allowed = false;
            for (allowed_bits) |ab| if (b == ab) {
                allowed = true;
            };
            if (!allowed) return error.BitsNotAllowed;
        }
    }
    if (cfg.calib_seqs <= 0 or cfg.seq_len <= 0 or cfg.qad_batch <= 0 or cfg.final_batch <= 0 or cfg.eval_seqs <= 0) return error.InvalidConfig;
    if (cfg.refine_passes < 0 or cfg.qad_steps < 0 or cfg.qad_val < 0 or cfg.qad_kl_layers < 0 or cfg.final_kl < 0) return error.InvalidConfig;
    if (cfg.final_kl > 0) {
        _ = logOrWarnFinalKl(allocator, options.log, "final_kl");
    }
    const zero_float_fields = [_]f64{
        cfg.smooth,       cfg.damp,       cfg.qad_lr_w,    cfg.qad_lr_p,
        cfg.qad_lr_cb,    cfg.qad_rfs_amp, cfg.final_lr_p, cfg.final_lr_cb,
        cfg.final_lr_cs,  cfg.final_lr_norm, cfg.warmup,
    };
    for (zero_float_fields) |v| try requirePositive(v, true);
    if (!std.mem.eql(u8, cfg.qad_surrogate, "ste") and !std.mem.eql(u8, cfg.qad_surrogate, "rfs")) return error.InvalidConfig;
    if (cfg.qad_rfs_amp > 0.2206) return error.InvalidConfig;

    try validateRegex(allocator, cfg.exclude);
    var drop_check = try DropFilter.compile(allocator, cfg.text_only, cfg.exclude_tensors);
    defer drop_check.deinit();
    if (drop_check.active() and !std.mem.eql(u8, cfg.format_version, "6.2")) {
        return error.TextOnlyRequiresHi2V62;
    }
    if (cfg.include == null) {
        cfg.include = defaultIncludeForSource(arena, io, cfg.src);
        if (cfg.include) |inc| {
            logWrite(allocator, options.log, "looped model: --include {s} (the routed experts; attention, controllers, sinks, convolutions and the vision tower stay dense)", .{inc});
        }
    }
    if (cfg.include) |inc| {
        if (inc.len > 0) try validateRegex(allocator, inc);
    }

    if (cfg.devices.len == 0) return error.InvalidConfig;
    const normalized_devices = try arena.alloc([]const u8, cfg.devices.len);
    var has_mps = false;
    for (cfg.devices, 0..) |raw, i| {
        const dev = try normalizeDevice(arena, raw, options.device_probe);
        if (std.mem.eql(u8, dev, "mps")) has_mps = true;
        normalized_devices[i] = dev;
    }
    if (has_mps and normalized_devices.len > 1) return error.MpsMultipleDevices;
    cfg.devices = normalized_devices;

    if (!cfg.allow_nonproduction) {
        var violation = false;
        if (cfg.calib == null) violation = true;
        if (!cfg.qad) violation = true;
        if (cfg.qad_steps <= 0) violation = true;
        if (cfg.allow_short_calib) violation = true;
        if (violation) return error.NonProductionSettings;
    }
    const calibrated = cfg.calib != null;
    if (!calibrated) {
        logWrite(allocator, options.log, "warning: non-production data-free quantization (no --calib) uses nearest rounding only; quick mode is NOT recommended for production checkpoints", .{});
        if (cfg.qad) logWrite(allocator, options.log, "warning: no calibration; QAD falls back to PTQ only (non-production)", .{});
    } else if (!cfg.qad) {
        logWrite(allocator, options.log, "warning: non-production PTQ-only mode (--no-qad) skips QAD distillation; quick/fast mode is NOT recommended for production quality checkpoints", .{});
    }

    var inputs = std.ArrayList([]const u8).empty;
    defer inputs.deinit(allocator);
    try inputs.append(allocator, cfg.src);
    if (cfg.calib) |paths| {
        for (paths) |p| try inputs.append(allocator, p);
    }
    if (cfg.eval_path) |ep| try inputs.append(allocator, ep);
    var outputs = std.ArrayList([]const u8).empty;
    defer outputs.deinit(allocator);
    try outputs.append(allocator, cfg.workdir.?);
    try outputs.append(allocator, cfg.dst);
    if (cfg.cache_dir) |c| try outputs.append(allocator, c);
    try checkOutputPaths(allocator, io, inputs.items, outputs.items);

    const facts = try checkInputs(allocator, io, &cfg, options.log);
    var info = try inspectModelFiltered(allocator, io, cfg.src, if (drop_check.active()) &drop_check else null);
    var info_owned = true;
    errdefer if (info_owned) info.deinit();

    if (calibrated and !is_qad) {
        const is_moe = info.is_moe or facts.fused_expert_tensors > 0;
        const calib_tokens = std.math.mul(i64, cfg.calib_seqs, cfg.seq_len) catch return error.InvalidConfig;
        const qad_active = cfg.qad and cfg.qad_steps > 0;
        const required = validateCalibBudget(calib_tokens, is_moe, cfg.allow_short_calib, qad_active) catch return error.CalibrationBudgetTooSmall;
        if (cfg.allow_short_calib and calib_tokens < required) {
            logWrite(allocator, options.log, "warning: allow_short_calib enabled with {d} tokens (< {d} minimum); non-production quick/smoke-test only, NOT recommended and non-conformant for production HI2 checkpoints", .{ calib_tokens, required });
        }
    }

    var estimates = try resourceEstimates(allocator, io, &cfg, &info, facts);
    var estimates_owned = true;
    errdefer if (estimates_owned) estimates.deinit(allocator);

    var identity: ?JsonValue = null;
    var identity_owned = true;
    errdefer if (identity_owned) {
        if (identity) |*id| id.deinit(allocator);
    };
    if (options.check_ownership) {
        const out_slice = [_][]const u8{cfg.dst};
        if (try ownershipNeedsIdentity(allocator, io, cfg.workdir.?, &out_slice)) {
            var id = try runIdentity(allocator, io, &cfg);
            errdefer id.deinit(allocator);
            try checkRunOwnership(allocator, io, cfg.workdir.?, &out_slice, &id);
            identity = id;
        } else {
            var dummy = JsonValue{ .object = JsonObject.empty };
            try checkRunOwnership(allocator, io, cfg.workdir.?, &out_slice, &dummy);
        }
    }

    const resolved = ResolvedConfig{
        .allocator = allocator,
        .config = cfg,
        .input_facts = facts,
        .checkpoint_info = info,
        .resource_estimates = estimates,
        .identity = identity,
    };
    cfg_owned = false;
    info_owned = false;
    estimates_owned = false;
    identity_owned = false;
    return resolved;
}

pub fn planRun(
    allocator: std.mem.Allocator,
    io: std.Io,
    rc: *const RunConfig,
    options: ResolveOptions,
) !JsonValue {
    var resolved = try resolveConfig(allocator, io, rc, options);
    defer resolved.deinit();
    const cfg = &resolved.config;
    const calibrated = cfg.calib != null;

    var bits_list = std.ArrayList(i64).empty;
    defer bits_list.deinit(allocator);
    const is_v6 = std.mem.eql(u8, cfg.format_version, "6.2") or std.mem.eql(u8, cfg.format_version, "6.3");
    const is_qad = std.mem.eql(u8, cfg.format_version, "qad");
    var v6_plan: ?CodePlan = null;
    if (is_qad) {
        // Full-model QAD refines an already quantized HI2 v6 checkpoint.
    } else if (is_v6) {
        const plan = try selectV6CodePlan(cfg.target_bpw);
        v6_plan = plan;
        var ids = [_]u8{ plan.low_id, plan.high_id };
        if (ids[0] > ids[1]) std.mem.swap(u8, &ids[0], &ids[1]);
        try bits_list.append(allocator, ids[0]);
        if (ids[1] != ids[0]) try bits_list.append(allocator, ids[1]);
    } else if (std.mem.eql(u8, cfg.format_version, FORMAT_VERSION_HI4)) {
        try bits_list.append(allocator, 4);
    } else if (cfg.bits) |bits| {
        for (bits) |b| try bits_list.append(allocator, b);
    } else {
        for (defaultBitsV5(cfg.target_bpw)) |b| try bits_list.append(allocator, b);
    }
    const bits_arr = try allocator.alloc(JsonValue, bits_list.items.len);
    for (bits_list.items, 0..) |b, i| bits_arr[i] = .{ .integer = b };

    const mode_sel = resolveExecutionMode(cfg, &resolved.checkpoint_info, resolved.input_facts);
    var exec_mode = mode_sel.mode;
    if (cfg.trust_remote_code) exec_mode = "inmemory";
    const moe_layout = mode_sel.moe_layout;
    const will_qad = cfg.qad and calibrated and cfg.qad_steps > 0;
    const is_moe = resolved.checkpoint_info.is_moe or resolved.input_facts.fused_expert_tensors > 0;
    const phases_list = [_]?[]const u8{
        "preflight",
        "ptq",
        if (will_qad) "qad" else null,
        "export",
        if (cfg.verify) "verify" else null,
    };
    var phase_count: usize = 0;
    for (phases_list) |p| if (p != null) {
        phase_count += 1;
    };
    const phases_arr = try allocator.alloc(JsonValue, phase_count);
    var pi: usize = 0;
    for (phases_list) |p| if (p) |phase| {
        phases_arr[pi] = try jsonString(allocator, phase);
        pi += 1;
    };

    var out = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = out };
        tmp.deinit(allocator);
    }
    try jsonObjectPut(allocator, &out, "schema_version", .{ .integer = SCHEMA_VERSION });
    try jsonObjectPutString(allocator, &out, "mode", "plan");
    try jsonObjectPutString(allocator, &out, "execution_mode", exec_mode);
    try jsonObjectPutString(allocator, &out, "model_dtype", cfg.model_dtype);
    try jsonObjectPutString(allocator, &out, "dense_dtype", cfg.dense_dtype);
    try jsonObjectPut(allocator, &out, "hardlink_untouched", .{ .boolean = cfg.hardlink_untouched });
    try jsonObjectPutString(allocator, &out, "engram_quant", cfg.engram_quant);
    try jsonObjectPutString(allocator, &out, "format_version", cfg.format_version);
    if (std.mem.eql(u8, cfg.format_version, "6.0") or std.mem.eql(u8, cfg.format_version, "6.1") or
        std.mem.eql(u8, cfg.format_version, "6.2") or std.mem.eql(u8, cfg.format_version, "6.3"))
    {
    }
    try jsonObjectPutString(allocator, &out, "codebook", cfg.codebook);
    try jsonObjectPut(allocator, &out, "target_bpw", .{ .float = cfg.target_bpw });
    if (v6_plan) |plan| {
        try jsonObjectPutString(allocator, &out, "low_code", plan.low_code);
        try jsonObjectPutString(allocator, &out, "high_code", plan.high_code);
        try jsonObjectPut(allocator, &out, "high_frac", .{ .float = plan.high_frac });
    }
    try jsonObjectPutOptionalString(allocator, &out, "bpw_map", cfg.bpw_map);
    try jsonObjectPut(allocator, &out, "bits", .{ .array = bits_arr });
    try jsonObjectPutString(allocator, &out, "rounding", if (calibrated) "gptq" else "nearest");
    try jsonObjectPut(allocator, &out, "post_gptq_col_scale", .{ .boolean = cfg.post_gptq_col_scale and calibrated });
    try jsonObjectPut(allocator, &out, "calibrated", .{ .boolean = calibrated });
    const calib_tokens: i64 = if (calibrated) (std.math.mul(i64, cfg.calib_seqs, cfg.seq_len) catch return error.InvalidConfig) else 0;
    try jsonObjectPut(allocator, &out, "calib_tokens_requested", .{ .integer = calib_tokens });
    try jsonObjectPut(allocator, &out, "min_calib_tokens", .{ .integer = if (calibrated) minCalibTokens(is_moe, will_qad) else 0 });
    try jsonObjectPut(allocator, &out, "allow_short_calib", .{ .boolean = cfg.allow_short_calib });
    try jsonObjectPut(allocator, &out, "allow_nonproduction", .{ .boolean = cfg.allow_nonproduction });
    if (cfg.blk_k) |bk| {
        try jsonObjectPut(allocator, &out, "blk_k", .{ .integer = bk });
    } else try jsonObjectPut(allocator, &out, "blk_k", .null);
    try jsonObjectPut(allocator, &out, "qad", .{ .boolean = will_qad });
    const dev_arr = try allocator.alloc(JsonValue, cfg.devices.len);
    for (cfg.devices, 0..) |d, i| dev_arr[i] = try jsonString(allocator, d);
    try jsonObjectPut(allocator, &out, "devices", .{ .array = dev_arr });
    if (resolved.checkpoint_info.layers) |l| {
        try jsonObjectPut(allocator, &out, "layers", .{ .integer = l });
    } else try jsonObjectPut(allocator, &out, "layers", .null);
    try jsonObjectPutString(allocator, &out, "moe_layout", moe_layout);
    try jsonObjectPut(allocator, &out, "expert_min_tokens", .{ .integer = cfg.expert_min_tokens });
    try jsonObjectPut(allocator, &out, "max_shard_mb", .{ .integer = cfg.max_shard_mb });
    const outputs_arr = try allocator.alloc(JsonValue, 1);
    outputs_arr[0] = try jsonString(allocator, cfg.dst);
    try jsonObjectPut(allocator, &out, "outputs", .{ .array = outputs_arr });
    try jsonObjectPut(allocator, &out, "phases", .{ .array = phases_arr });
    try jsonObjectPutString(allocator, &out, "native_runtime", "not_measured");
    try jsonObjectPut(allocator, &out, "resource_estimates", try cloneJson(allocator, &resolved.resource_estimates));
    try jsonObjectPut(allocator, &out, "config", try configDict(cfg, allocator));
    try jsonObjectPut(allocator, &out, "eligible", try resolved.input_facts.toJson(allocator));
    try jsonObjectPutString(allocator, &out, "src", cfg.src);
    try jsonObjectPutString(allocator, &out, "dst", cfg.dst);
    try jsonObjectPutString(allocator, &out, "workdir", cfg.workdir.?);
    return .{ .object = out };
}

pub const RunBackend = struct {
    context: ?*anyopaque = null,
    execute: *const fn (
        context: ?*anyopaque,
        allocator: std.mem.Allocator,
        io: std.Io,
        resolved: *const ResolvedConfig,
        calib_file: ?[]const u8,
        exec_mode: []const u8,
        moe_layout: []const u8,
        progress: ?*Progress,
    ) anyerror!JsonValue,
};

// ---------------------------------------------------------------------------
// Native HI2 v6.2 quantization backend
// ---------------------------------------------------------------------------
pub const QUANT_COL_SEED: u32 = 0x12345678;
pub const QUANT_ROW_SEED: u32 = 0x9E3779B9;

fn quantColSign(seed: u32, idx: u32) f32 {
    const h = (seed ^ idx) *% 2654435761;
    return if ((h >> 31) != 0) -1.0 else 1.0;
}

fn quantFwht128Inplace(s: *[128]f64) void {
    var n: usize = 1;
    while (n < 128) : (n *= 2) {
        var i: usize = 0;
        while (i < 128) : (i += 2 * n) {
            for (0..n) |j| {
                const a = s[i + j];
                const b = s[i + n + j];
                s[i + j] = a + b;
                s[i + n + j] = a - b;
            }
        }
    }
    const scale: f64 = 1.0 / @sqrt(@as(f64, 128.0));
    for (s) |*v| v.* *= scale;
}

fn quantRotate128Inplace(vec: *[128]f32, col_off: u32, seed: u32) void {
    var tmp: [128]f64 = undefined;
    for (vec, 0..) |v, i| {
        const sign: f64 = @floatCast(quantColSign(seed, col_off +% @as(u32, @intCast(i))));
        tmp[i] = @as(f64, v) * sign;
    }
    quantFwht128Inplace(&tmp);
    for (vec, 0..) |*dst, i| dst.* = @floatCast(tmp[i]);
}

fn quantRotateRow(row: []f32) !void {
    if (row.len % 128 != 0) return error.InvalidRotationLength;
    var base: usize = 0;
    while (base < row.len) : (base += 128) {
        const tile: *[128]f32 = row[base..][0..128];
        quantRotate128Inplace(tile, @intCast(base), QUANT_COL_SEED);
    }
}

fn quantRowRms(row: []const f32) f32 {
    if (row.len == 0) return 0.0;
    var sum_sq: f64 = 0.0;
    for (row) |x| {
        const v: f64 = @floatCast(x);
        sum_sq += v * v;
    }
    return @floatCast(@sqrt(sum_sq / @as(f64, @floatFromInt(row.len))));
}

fn quantRoundHalfEven(x: f32) f32 {
    if (!std.math.isFinite(x)) return x;
    const fl = @floor(x);
    const frac = x - fl;
    if (frac < 0.5) return fl;
    if (frac > 0.5) return fl + 1.0;
    if (@abs(fl) < 8388608.0) {
        const fli: i64 = @intFromFloat(fl);
        return if (@mod(fli, 2) == 0) fl else fl + 1.0;
    }
    return fl;
}

fn quantSqnrDb(sumsq: f64, sumerr: f64) ?f64 {
    if (sumsq <= 0.0) return if (sumerr == 0.0) 0.0 else null;
    if (sumerr <= 0.0) return null;
    if (!std.math.isFinite(sumerr)) return null;
    return 10.0 * std.math.log10(sumsq / sumerr);
}

fn codecForName(map: ?[]const u8, name: []const u8, default: codecs_extra.Codec) !codecs_extra.Codec {
    const raw = map orelse return default;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |entry| {
        const eq = std.mem.indexOfScalar(u8, entry, '=') orelse continue;
        const key = std.mem.trim(u8, entry[0..eq], " \t\r\n");
        if (!std.mem.eql(u8, key, name)) continue;
        const val = std.mem.trim(u8, entry[eq + 1 ..], " \t\r\n");
        const bpw = std.fmt.parseFloat(f64, val) catch return error.InvalidBpwMap;
        if (!(bpw >= 1.5 and bpw <= 8.0)) return error.InvalidBpwMap;
        return quantSelectCodec(bpw);
    }
    return default;
}

fn quantSelectCodec(target_bpw: f64) codecs_extra.Codec {
    var best = codecs_extra.CODECS[0];
    var best_diff = @abs(target_bpw - @as(f64, best.bpw()));
    for (codecs_extra.CODECS[1..]) |codec| {
        const diff = @abs(target_bpw - @as(f64, codec.bpw()));
        if (diff < best_diff - 1e-9 or
            (@abs(diff - best_diff) <= 1e-9 and codec.bpw_x100 < best.bpw_x100))
        {
            best = codec;
            best_diff = diff;
        }
    }
    return best;
}

const QuantOutTensor = struct {
    name: []const u8,
    dtype: DType,
    shape: []const usize,
    data: []const u8,
};

fn quantWriteSafetensors(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    tensors: []const QuantOutTensor,
) !void {
    var header_obj = JsonObject.empty;
    defer {
        var tmp = JsonValue{ .object = header_obj };
        tmp.deinit(allocator);
    }
    var offset: usize = 0;
    for (tensors) |t| {
        var entry = JsonObject.empty;
        var entry_owned = true;
        errdefer {
            if (entry_owned) {
                var tmp = JsonValue{ .object = entry };
                tmp.deinit(allocator);
            }
        }
        try jsonObjectPutString(allocator, &entry, "dtype", t.dtype.name());
        const shape_arr = try allocator.alloc(JsonValue, t.shape.len);
        for (t.shape, 0..) |d, i| shape_arr[i] = .{ .integer = @intCast(d) };
        try jsonObjectPut(allocator, &entry, "shape", .{ .array = shape_arr });
        const end = std.math.add(usize, offset, t.data.len) catch return error.ShapeOverflow;
        const off_arr = try allocator.alloc(JsonValue, 2);
        off_arr[0] = .{ .integer = @intCast(offset) };
        off_arr[1] = .{ .integer = @intCast(end) };
        try jsonObjectPut(allocator, &entry, "data_offsets", .{ .array = off_arr });
        try jsonObjectPut(allocator, &header_obj, t.name, .{ .object = entry });
        entry_owned = false;
        offset = end;
    }
    const header_val = JsonValue{ .object = header_obj };
    const header_bytes = try jsonToCompactAlloc(allocator, &header_val);
    defer allocator.free(header_bytes);
    try ensureParentDir(io, path);
    var af = try std.Io.Dir.cwd().createFileAtomic(io, path, .{
        .permissions = std.Io.File.Permissions.fromMode(0o600),
        .make_path = true,
        .replace = true,
    });
    defer af.deinit(io);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @intCast(header_bytes.len), .little);
    try af.file.writeStreamingAll(io, &len_buf);
    try af.file.writeStreamingAll(io, header_bytes);
    for (tensors) |t| {
        if (t.data.len > 0) try af.file.writeStreamingAll(io, t.data);
    }
    try af.file.sync(io);
    try af.replace(io);
}

const QUANT_QAD_OBJECTIVE: []const u8 = "weight_mse";

const QuantTensorStats = struct {
    rows: usize = 0,
    cols: usize = 0,
    weights: u64 = 0,
    bytes: u64 = 0,
    sumsq: f64 = 0.0,
    sumerr: f64 = 0.0,
    qad_ran: bool = false,
    qad_reason: ?[]const u8 = null,
    qad_objective: ?[]const u8 = null,
    qad_before_sumerr: f64 = 0.0,
    qad_sqnr_before_db: ?f64 = null,
    qad_sqnr_after_db: ?f64 = null,
    qad_sqnr_delta_db: ?f64 = null,
};

const QuantQadRefineOutcome = struct {
    ran: bool = false,
    reason: ?[]const u8 = null,
    before_sumerr: f64 = 0.0,
    after_sumerr: f64 = 0.0,
    sqnr_before_db: ?f64 = null,
    sqnr_after_db: ?f64 = null,
    sqnr_delta_db: ?f64 = null,
};

fn quantSqnrDeltaDb(sumsq: f64, before_err: f64, after_err: f64) ?f64 {
    const before = quantSqnrDb(sumsq, before_err);
    const after = quantSqnrDb(sumsq, after_err);
    if (before != null and after != null) return after.? - before.?;
    if (after_err <= before_err) return 0.0;
    return null;
}

fn quantQadUnsupportedReason(
    codec: codecs_extra.Codec,
    cols: usize,
    blk_k: usize,
    has_blk_scales: bool,
) ?[]const u8 {
    if (codec.n_words == 0 or codec.n_words > codecs_extra.MAX_WORDS) return "unsupported_codec";
    if (has_blk_scales and (blk_k == 0 or cols % blk_k != 0)) return "unsupported_block_scale_layout";
    return null;
}

/// Weight-level QAD polish for an encoded v6.2 tensor: closed-form least-squares
/// scale refit against the rotated original using the decoded tile codes.
/// Mirrors `qad_v6.refineRowScalesClosedForm` / `hi2_v62.qadRefineRowScales`
/// row-scale math, generalized to include the encoded block scales when
/// present. Codes are frozen, so the bitstream layout and BPW are unchanged.
fn quantQadRefineTensor(
    allocator: std.mem.Allocator,
    data: []const f32,
    rows: usize,
    cols: usize,
    codes: []const u32,
    tile_off: []const u32,
    tile_ids: []const u8,
    row_scale: []f32,
    blk_scales: ?[]f16,
    blk_k: usize,
    sumsq: f64,
    before_sumerr: f64,
) !QuantQadRefineOutcome {
    const n_blk: usize = if (blk_scales != null) cols / blk_k else 0;
    const q = try allocator.alloc(i8, rows * cols);
    defer allocator.free(q);
    try codecs_extra.decodeTiles(
        codecs_extra.Words.init(codes),
        tile_off,
        tile_ids,
        @intCast(rows),
        @intCast(cols),
        .{ .strict = true },
        q,
    );

    const old_scales = try allocator.dupe(f32, row_scale);
    defer allocator.free(old_scales);
    const old_blk: ?[]f16 = if (blk_scales) |bs| try allocator.dupe(f16, bs) else null;
    defer if (old_blk) |bs| allocator.free(bs);
    const row_buf = try allocator.alloc(f32, cols);
    defer allocator.free(row_buf);

    const max_f32: f64 = 3.4028234663852886e38;
    const max_f16: f64 = 65504.0;
    var total_after: f64 = 0.0;
    for (0..rows) |r| {
        @memcpy(row_buf, data[r * cols ..][0..cols]);
        try quantRotateRow(row_buf);
        const qrow = q[r * cols ..][0..cols];
        const old_scale = old_scales[r];
        var old_err: f64 = 0.0;
        var num: f64 = 0.0;
        var den: f64 = 0.0;
        for (0..cols) |c| {
            const x: f64 = @floatCast(row_buf[c]);
            const qv: f64 = @floatFromInt(qrow[c]);
            const rel_f32: f32 = if (blk_scales) |bs| @floatCast(bs[r * n_blk + c / blk_k]) else 1.0;
            const old_eff: f64 = @floatCast(old_scale * rel_f32);
            const d = qv * old_eff - x;
            old_err += d * d;
            const qrel = qv * @as(f64, @floatCast(rel_f32));
            num += x * qrel;
            den += qrel * qrel;
        }
        var new_scale = old_scale;
        if (den > 0.0) {
            const cand = num / den;
            if (std.math.isFinite(cand) and cand > 0.0 and cand <= max_f32) {
                const cand_f32: f32 = @floatCast(cand);
                if (std.math.isFinite(cand_f32) and cand_f32 > 0.0) new_scale = cand_f32;
            }
        }
        row_scale[r] = new_scale;

        if (blk_scales) |bs| {
            if (new_scale > 0.0) {
                for (0..n_blk) |b| {
                    const lo = b * blk_k;
                    const hi = lo + blk_k;
                    var bnum: f64 = 0.0;
                    var bden: f64 = 0.0;
                    for (lo..hi) |c| {
                        const x: f64 = @floatCast(row_buf[c]);
                        const qv: f64 = @floatFromInt(qrow[c]);
                        bnum += x * qv;
                        bden += qv * qv;
                    }
                    if (bden > 0.0) {
                        const rel = bnum / (@as(f64, @floatCast(new_scale)) * bden);
                        if (std.math.isFinite(rel) and rel > 0.0 and rel <= max_f16) {
                            const rel_f32: f32 = @floatCast(rel);
                            const h: f16 = @floatCast(rel_f32);
                            const hf: f32 = @floatCast(h);
                            if (std.math.isFinite(hf) and hf > 0.0) bs[r * n_blk + b] = h;
                        }
                    }
                }
            }
        }

        var new_err: f64 = 0.0;
        for (0..cols) |c| {
            const x: f64 = @floatCast(row_buf[c]);
            const qv: f64 = @floatFromInt(qrow[c]);
            const rel_f32: f32 = if (blk_scales) |bs| @floatCast(bs[r * n_blk + c / blk_k]) else 1.0;
            const eff: f64 = @floatCast(row_scale[r] * rel_f32);
            const d = qv * eff - x;
            new_err += d * d;
        }
        if (new_err <= old_err) {
            total_after += new_err;
        } else {
            row_scale[r] = old_scale;
            if (blk_scales) |bs| {
                const old_row = old_blk.?[r * n_blk ..][0..n_blk];
                @memcpy(bs[r * n_blk ..][0..n_blk], old_row);
            }
            total_after += old_err;
        }
    }

    var outcome = QuantQadRefineOutcome{
        .ran = true,
        .before_sumerr = before_sumerr,
        .after_sumerr = total_after,
        .sqnr_before_db = quantSqnrDb(sumsq, before_sumerr),
        .sqnr_after_db = quantSqnrDb(sumsq, total_after),
        .sqnr_delta_db = quantSqnrDeltaDb(sumsq, before_sumerr, total_after),
    };
    if (total_after > before_sumerr) {
        @memcpy(row_scale, old_scales);
        if (blk_scales) |bs| @memcpy(bs, old_blk.?);
        outcome.after_sumerr = before_sumerr;
        outcome.sqnr_after_db = outcome.sqnr_before_db;
        outcome.sqnr_delta_db = 0.0;
    }
    return outcome;
}

fn quantEncodeMatrixData(
    allocator: std.mem.Allocator,
    out_alloc: std.mem.Allocator,
    out_fields: *std.ArrayList(QuantOutTensor),
    name: []const u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    codec: codecs_extra.Codec,
    blk_k: usize,
    qad: bool,
) !QuantTensorStats {
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
        return error.InvalidMatrixShape;
    if (blk_k != 0 and (blk_k % 128 != 0 or cols % blk_k != 0))
        return error.InvalidBlockSize;
    const total = std.math.mul(usize, rows, cols) catch return error.InvalidMatrixShape;
    if (data.len != total) return error.InvalidMatrixShape;

    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const n_tiles = n_rt * n_kt;
    const n_blk = if (blk_k == 0) 0 else cols / blk_k;
    const n_words: usize = @intCast(codec.n_words);

    const out_words = try out_alloc.alloc(u32, n_tiles * n_words);
    const tile_off = try out_alloc.alloc(u32, n_tiles + 1);
    const tile_ids = try out_alloc.alloc(u8, n_tiles);
    const scales = try out_alloc.alloc(f32, rows);
    const blk_scales: ?[]f16 = if (n_blk == 0) null else try out_alloc.alloc(f16, rows * n_blk);

    const group = try allocator.alloc(f32, 16 * cols);
    defer allocator.free(group);

    var stats = QuantTensorStats{
        .rows = rows,
        .cols = cols,
        .weights = @intCast(rows * cols),
        .bytes = @intCast(out_words.len * 4 + tile_off.len * 4 + tile_ids.len +
            scales.len * 4 + (if (blk_scales) |bs| bs.len * 2 else 0)),
    };
    @memset(tile_ids, codec.code_id);
    tile_off[0] = 0;
    for (0..n_tiles) |tid| {
        tile_off[tid + 1] = @intCast((tid + 1) * n_words);
    }

    var stack_target: [256]f32 = undefined;
    var stack_q: [256]i8 = undefined;
    const qmax: i32 = switch (codec.fam) {
        .plain6 => 31,
        .plain7 => 63,
        .plain8 => 127,
        else => 0,
    };

    for (0..n_rt) |rt| {
        for (0..16) |rr| {
            const r = rt * 16 + rr;
            const src = data[r * cols ..][0..cols];
            const dst = group[rr * cols ..][0..cols];
            @memcpy(dst, src);
            try quantRotateRow(dst);
            const rms = quantRowRms(dst);
            const sigma = @as(f32, codec.sigma_c);
            const sc: f32 = if (rms > 0.0 and sigma > 0.0) rms / sigma else 1.0;
            scales[r] = sc;
            if (blk_scales) |bs| {
                for (0..n_blk) |b| {
                    const lo = b * blk_k;
                    const hi = lo + blk_k;
                    const brms = quantRowRms(dst[lo..hi]);
                    const rel: f32 = if (rms == 0.0 or brms == 0.0) 1.0 else brms / rms;
                    bs[r * n_blk + b] = @floatCast(rel);
                }
            }
        }
        for (0..n_kt) |kt| {
            const tid = rt * n_kt + kt;
            const words = out_words[tid * n_words ..][0..n_words];
            const b_idx = if (n_blk == 0) 0 else (kt * 16) / blk_k;
            if (codec.isPlain()) {
                for (0..16) |rr| {
                    const r = rt * 16 + rr;
                    const rel: f32 = if (blk_scales) |bs| @floatCast(bs[r * n_blk + b_idx]) else 1.0;
                    const eff = scales[r] * rel;
                    const safe = @max(eff, 1e-30);
                    for (0..16) |cc| {
                        const orig = group[rr * cols + kt * 16 + cc];
                        const ratio = orig / safe;
                        const rounded = quantRoundHalfEven(ratio);
                        const clamped = std.math.clamp(rounded, -@as(f32, @floatFromInt(qmax)), @as(f32, @floatFromInt(qmax)));
                        const qi: i32 = @intFromFloat(clamped);
                        stack_q[rr * 16 + cc] = @intCast(qi);
                        const recon: f64 = @as(f64, @floatFromInt(qi)) * @as(f64, eff);
                        const orig64: f64 = orig;
                        stats.sumsq += orig64 * orig64;
                        const d = recon - orig64;
                        stats.sumerr += d * d;
                    }
                }
                try codecs_extra.packPlainTile(codec, &stack_q, words);
            } else {
                for (0..16) |rr| {
                    const r = rt * 16 + rr;
                    const rel: f32 = if (blk_scales) |bs| @floatCast(bs[r * n_blk + b_idx]) else 1.0;
                    const eff = scales[r] * rel;
                    const safe = @max(eff, 1e-30);
                    for (0..16) |cc| {
                        stack_target[rr * 16 + cc] = group[rr * cols + kt * 16 + cc] / safe;
                    }
                }
                try codecs_extra.encodeU24Tile(codec, &stack_target, words, &stack_q);
                for (0..16) |rr| {
                    const r = rt * 16 + rr;
                    const rel: f32 = if (blk_scales) |bs| @floatCast(bs[r * n_blk + b_idx]) else 1.0;
                    const eff = scales[r] * rel;
                    for (0..16) |cc| {
                        const orig = group[rr * cols + kt * 16 + cc];
                        const recon: f64 = @as(f64, @floatFromInt(stack_q[rr * 16 + cc])) * @as(f64, eff);
                        const orig64: f64 = orig;
                        stats.sumsq += orig64 * orig64;
                        const d = recon - orig64;
                        stats.sumerr += d * d;
                    }
                }
            }
        }
    }

    if (qad) {
        if (quantQadUnsupportedReason(codec, cols, blk_k, blk_scales != null)) |reason| {
            stats.qad_reason = reason;
        } else {
            const before_sumerr = stats.sumerr;
            const outcome = try quantQadRefineTensor(
                allocator,
                data,
                rows,
                cols,
                out_words,
                tile_off,
                tile_ids,
                scales,
                blk_scales,
                blk_k,
                stats.sumsq,
                before_sumerr,
            );
            if (outcome.ran) {
                stats.qad_ran = true;
                stats.qad_objective = QUANT_QAD_OBJECTIVE;
                stats.qad_before_sumerr = before_sumerr;
                stats.qad_sqnr_before_db = outcome.sqnr_before_db;
                stats.qad_sqnr_after_db = outcome.sqnr_after_db;
                stats.qad_sqnr_delta_db = outcome.sqnr_delta_db;
                stats.sumerr = outcome.after_sumerr;
            } else {
                stats.qad_reason = outcome.reason orelse "unsupported_tensor";
            }
        }
    }

    const base = if (std.mem.endsWith(u8, name, ".weight"))
        name[0 .. name.len - ".weight".len]
    else
        name;
    const codes_name = try std.fmt.allocPrint(out_alloc, "{s}.hi2v6_codes", .{base});
    const off_name = try std.fmt.allocPrint(out_alloc, "{s}.hi2v6_tile_off", .{base});
    const ids_name = try std.fmt.allocPrint(out_alloc, "{s}.hi2v6_tile_code_id", .{base});
    const scale_name = try std.fmt.allocPrint(out_alloc, "{s}.hi2v6_row_scale", .{base});
    const codes_shape = try out_alloc.alloc(usize, 1);
    codes_shape[0] = out_words.len;
    const off_shape = try out_alloc.alloc(usize, 1);
    off_shape[0] = tile_off.len;
    const ids_shape = try out_alloc.alloc(usize, 1);
    ids_shape[0] = tile_ids.len;
    const scale_shape = try out_alloc.alloc(usize, 1);
    scale_shape[0] = scales.len;
    try out_fields.append(out_alloc, .{
        .name = codes_name,
        .dtype = .i32,
        .shape = codes_shape,
        .data = std.mem.sliceAsBytes(out_words),
    });
    try out_fields.append(out_alloc, .{
        .name = off_name,
        .dtype = .i32,
        .shape = off_shape,
        .data = std.mem.sliceAsBytes(tile_off),
    });
    try out_fields.append(out_alloc, .{
        .name = ids_name,
        .dtype = .u8,
        .shape = ids_shape,
        .data = tile_ids,
    });
    try out_fields.append(out_alloc, .{
        .name = scale_name,
        .dtype = .f32,
        .shape = scale_shape,
        .data = std.mem.sliceAsBytes(scales),
    });
    if (blk_scales) |bs| {
        const blk_name = try std.fmt.allocPrint(out_alloc, "{s}.hi2v6_blk_scale", .{base});
        const blk_shape = try out_alloc.alloc(usize, 2);
        blk_shape[0] = rows;
        blk_shape[1] = n_blk;
        try out_fields.append(out_alloc, .{
            .name = blk_name,
            .dtype = .f16,
            .shape = blk_shape,
            .data = std.mem.sliceAsBytes(bs),
        });
    }
    return stats;
}

fn quantEncodeTensor(
    allocator: std.mem.Allocator,
    out_alloc: std.mem.Allocator,
    out_fields: *std.ArrayList(QuantOutTensor),
    sf: *SafetensorsFile,
    name: []const u8,
    codec: codecs_extra.Codec,
    blk_k: usize,
    qad: bool,
) !QuantTensorStats {
    const meta = sf.entries.get(name) orelse return error.TensorNotFound;
    if (meta.shape.len != 2) return error.InvalidMatrixShape;
    const rows = meta.shape[0];
    const cols = meta.shape[1];
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
        return error.InvalidMatrixShape;
    if (blk_k != 0 and (blk_k % 128 != 0 or cols % blk_k != 0))
        return error.InvalidBlockSize;
    var tensor = try sf.loadTensor(allocator, name);
    defer tensor.deinit();
    const data = try tensor.toF32Alloc(allocator);
    defer allocator.free(data);
    return try quantEncodeMatrixData(allocator, out_alloc, out_fields, name, rows, cols, data, codec, blk_k, qad);
}

const Hi4LayerHessianStat = struct {
    name: []const u8,
    samples: usize,
    cols: usize,
    trace: f64,
    mean_diag: f64,
    frobenius: f64,
};

fn hi4PathEndsWith(path: []const u8, suffix: []const u8) bool {
    if (path.len < suffix.len) return false;
    return std.ascii.eqlIgnoreCase(path[path.len - suffix.len ..], suffix);
}

fn hi4IsCorpusTextPath(path: []const u8) bool {
    return hi4PathEndsWith(path, ".txt") or
        hi4PathEndsWith(path, ".jsonl") or
        hi4PathEndsWith(path, ".json");
}

const Hi4PipelineCalibration = struct {
    allocator: std.mem.Allocator,
    corpus_hash: [64]u8,
    token_count: usize = 0,
    calibration_windows: usize = 0,

    pub fn deinit(self: *Hi4PipelineCalibration) void {
        self.* = undefined;
    }
};

fn loadHi4PipelineCalibration(
    allocator: std.mem.Allocator,
    io: std.Io,
    cfg: *const RunConfig,
    collector: *lfm3_feed.ActivationCollector,
) !Hi4PipelineCalibration {
    const paths = cfg.calib orelse return error.Hi4CalibrationRequired;
    if (paths.len == 0) return error.Hi4CalibrationRequired;
    for (paths) |path| {
        if (!hi4IsCorpusTextPath(path)) return error.Hi4CalibrationCorpusRequired;
    }
    if (cfg.calib_seqs <= 0 or cfg.seq_len <= 0) return error.InvalidConfig;
    const n_seq = std.math.cast(usize, cfg.calib_seqs) orelse return error.InvalidConfig;
    const seq_len = std.math.cast(usize, cfg.seq_len) orelse return error.InvalidConfig;
    const max_tokens = std.math.mul(usize, n_seq, seq_len) catch return error.InvalidConfig;

    var model = try lfm3_feed.loadCheckpointDir(allocator, io, cfg.src);
    defer model.deinit();
    var corpus = try lfm3_feed.tokenizeCorpusFiles(
        allocator,
        io,
        model.tokenizer_path,
        paths,
        max_tokens,
    );
    defer corpus.deinit();
    if (corpus.tokens.len == 0) return error.EmptyCalibrationCorpus;
    if (corpus.tokens.len < max_tokens and !cfg.allow_short_calib) {
        return error.CalibrationCorpusTooShort;
    }
    const windows = (corpus.tokens.len + seq_len - 1) / seq_len;
    try model.runCalibration(collector, corpus.tokens, seq_len);
    try collector.validate();
    return .{
        .allocator = allocator,
        .corpus_hash = corpus.hash,
        .token_count = corpus.tokens.len,
        .calibration_windows = windows,
    };
}

const Hi4PipelineCalibratedLayer = struct {
    tensor: hi4.Hi4Tensor,
    stat: Hi4LayerHessianStat,
};

fn quantizeHi4CalibratedLayer(
    allocator: std.mem.Allocator,
    tensor_allocator: std.mem.Allocator,
    name: []const u8,
    data: []const f32,
    rows: usize,
    cols: usize,
    collector: *const lfm3_feed.ActivationCollector,
    do_qad: bool,
    act_order: bool,
    damp: f64,
) !Hi4PipelineCalibratedLayer {
    const summary = try collector.summary(name);
    if (summary.cols != cols) return error.Hi4ActivationWidthMismatch;
    const mean = try collector.meanHessianAlloc(allocator, name);
    defer allocator.free(mean);
    const trace = summary.trace;
    const frob_sq = summary.frobenius * summary.frobenius;
    if (!std.math.isFinite(trace) or !std.math.isFinite(frob_sq)) {
        return error.InvalidCalibrationHessian;
    }
    const h_rot = try hi4_calib.rotateHessianF64(
        allocator,
        mean,
        cols,
        hi4.HI4_SEED_COL,
        0,
    );
    defer allocator.free(h_rot);

    const act = try collector.sample(name);
    if (act.cols != cols) return error.Hi4ActivationWidthMismatch;
    _ = act_order;

    // Canonical single-version HI4 encoder (`midrise16 = true`, pre-FWHT `esc_cols`).
    const res = try hi4.quantizeMatrixHi4V2(
        tensor_allocator,
        try hi4.F32View.init(data, rows, cols),
        .{
            .group = hi4.HI4_GROUP,
            .had_block = hi4.HI4_ROT,
            .k_out = hi4.recommendedKOutForLayer(name),
            .midrise16 = true,
            .use_asym_zp = false,
            .dense_damp = damp,
            .qad = do_qad,
            .h_rot = .{ .f64 = try hi4.F64View.init(h_rot, cols, cols) },
        },
    );
    if (res.packed_input_major.len != 0) tensor_allocator.free(res.packed_input_major);
    const tensor = res.tensor;
    return .{
        .tensor = tensor,
        .stat = .{
            .name = name,
            .samples = summary.samples,
            .cols = cols,
            .trace = trace,
            .mean_diag = summary.mean_diag,
            .frobenius = summary.frobenius,
        },
    };
}

fn hi4ExportOptionsForConfig(
    cfg: *const RunConfig,
    corpus_hash: []const u8,
) hi4_act_qad.ExportOptions {
    return .{
        .group = hi4.HI4_GROUP,
        .gptq = true,
        .qad = cfg.qad,
        .act_order = cfg.act_order,
        .escape_cols_frac = 0.0,
        .activation_qad = true,
        .activation_bits = .int4,
        .activation_symmetric = false,
        .calibrated = true,
        .corpus_hash = corpus_hash,
        .damp = cfg.damp,
        .verify = cfg.verify,
    };
}

fn hi4ActQadFields(
    allocator: std.mem.Allocator,
    fields: []const hi4.TensorField,
) ![]hi4_act_qad.TensorField {
    const out = try allocator.alloc(hi4_act_qad.TensorField, fields.len);
    errdefer allocator.free(out);
    for (fields, 0..) |field, i| {
        const dtype = hi4_act_qad.FieldDType.fromSafetensorsName(
            field.dtype.safetensorsName(),
        ) catch return error.UnsupportedFieldDType;
        out[i] = .{
            .name = field.name,
            .dtype = dtype,
            .shape = field.shape,
            .data = field.data,
        };
    }
    return out;
}

fn hi4BoolText(value: bool) []const u8 {
    return if (value) "true" else "false";
}

fn hi4SafetensorsMetadata(
    corpus_hash: []const u8,
    group_str: []const u8,
    calibrated: bool,
    gptq: bool,
    act_order: bool,
    qad: bool,
    activation_qad: bool,
) [9]hi4_act_qad.SafetensorsMetadataEntry {
    return .{
        .{ .key = "format", .value = "pt" },
        .{ .key = "hi4_version", .value = hi4.HI4_VERSION },
        .{ .key = "calibrated", .value = hi4BoolText(calibrated) },
        .{ .key = "gptq", .value = hi4BoolText(gptq) },
        .{ .key = "act_order", .value = hi4BoolText(act_order) },
        .{ .key = "qad", .value = hi4BoolText(qad) },
        .{ .key = "activation_qad", .value = hi4BoolText(activation_qad) },
        .{ .key = "corpus_hash", .value = corpus_hash },
        .{ .key = "group_size", .value = group_str },
    };
}

fn hi4HessianStatsJson(
    allocator: std.mem.Allocator,
    stats: []const Hi4LayerHessianStat,
) !JsonValue {
    const arr = try allocator.alloc(JsonValue, stats.len);
    var built: usize = 0;
    errdefer {
        for (arr[0..built]) |*item| item.deinit(allocator);
        allocator.free(arr);
    }
    for (stats) |stat| {
        var obj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = obj };
            tmp.deinit(allocator);
        }
        try jsonObjectPutString(allocator, &obj, "name", stat.name);
        try jsonObjectPut(allocator, &obj, "samples", .{ .integer = @intCast(stat.samples) });
        try jsonObjectPut(allocator, &obj, "cols", .{ .integer = @intCast(stat.cols) });
        try jsonObjectPut(allocator, &obj, "trace", .{ .float = stat.trace });
        try jsonObjectPut(allocator, &obj, "mean_diag", .{ .float = stat.mean_diag });
        try jsonObjectPut(allocator, &obj, "frobenius", .{ .float = stat.frobenius });
        try jsonObjectPut(allocator, &obj, "damped_cholesky", .{ .boolean = true });
        arr[built] = .{ .object = obj };
        built += 1;
    }
    return .{ .array = arr };
}

fn quantizeRunBackendHi4(
    allocator: std.mem.Allocator,
    io: std.Io,
    resolved: *const ResolvedConfig,
    progress: ?*Progress,
) anyerror!JsonValue {
    const cfg = &resolved.config;
    const start_ns = std.Io.Clock.awake.now(io).nanoseconds;
    var out_arena = std.heap.ArenaAllocator.init(allocator);
    defer out_arena.deinit();
    const oa = out_arena.allocator();
    var all_fields = std.ArrayList(hi4.TensorField).empty;
    defer all_fields.deinit(oa);
    var hessian_stats = std.ArrayList(Hi4LayerHessianStat).empty;
    defer hessian_stats.deinit(oa);
    var sqnr_samples = std.ArrayList(hi4_act_qad.SqnrSample).empty;
    defer sqnr_samples.deinit(allocator);

    var cp = try Checkpoint.open(allocator, io, cfg.src);
    defer cp.deinit();

    var include_re: ?Regex = null;
    defer if (include_re) |*r| r.deinit();
    if (cfg.include) |pat| {
        if (pat.len > 0) include_re = Regex.compile(allocator, pat) catch return error.InvalidRegex;
    }
    var exclude_re = Regex.compile(allocator, cfg.exclude) catch return error.InvalidRegex;
    defer exclude_re.deinit();
    const inc_ptr = optRegexPtr(&include_re);

    const names = try allocator.alloc([]const u8, cp.weight_map.count());
    defer allocator.free(names);
    var ni: usize = 0;
    var name_it = cp.weight_map.keyIterator();
    while (name_it.next()) |k| {
        names[ni] = k.*;
        ni += 1;
    }
    std.mem.sort([]const u8, names, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);

    var collector = lfm3_feed.ActivationCollector.init(allocator);
    defer collector.deinit();
    for (names) |name| {
        const shard = cp.weight_map.get(name) orelse continue;
        const sf = try cp.getHandle(shard);
        const meta = sf.entries.get(name) orelse return error.TensorNotFound;
        if (!isEligibleHi4(name, meta.shape, meta.dtype.isModelFloatEligible(), inc_ptr, &exclude_re)) continue;
        if (meta.shape.len < 2) return error.InvalidTensorShape;
        try collector.expectLayer(name, meta.shape[1]);
    }
    var calib = try loadHi4PipelineCalibration(allocator, io, cfg, &collector);
    defer calib.deinit();

    const export_opts = hi4ExportOptionsForConfig(cfg, calib.corpus_hash[0..]);
    const act_order_applied = cfg.act_order and export_opts.gptq and export_opts.calibrated;
    var quantized_layers: usize = 0;
    var copied_tensors: usize = 0;
    var weights: u64 = 0;
    var qbytes: u64 = 0;

    for (names) |name| {
        const shard = cp.weight_map.get(name) orelse continue;
        const sf = try cp.getHandle(shard);
        const meta = sf.entries.get(name) orelse return error.TensorNotFound;
        const shape = meta.shape;
        const floating = meta.dtype.isModelFloatEligible();
        if (!isEligibleHi4(name, shape, floating, inc_ptr, &exclude_re)) {
            const field_dtype = try hi4.FieldDType.fromSafetensorsName(meta.dtype.name());
            const header_len_u64 = std.mem.readInt(u64, sf.bytes[0..8], .little);
            const data_base = 8 + @as(usize, @intCast(header_len_u64));
            const start_file = data_base + meta.data_start;
            const end_file = data_base + meta.data_end;
            if (end_file > sf.bytes.len or start_file > end_file) return error.InvalidSafetensors;
            const shape_copy = try oa.alloc(usize, shape.len);
            if (shape.len > 0) @memcpy(shape_copy, shape);
            try all_fields.append(oa, .{
                .name = try oa.dupe(u8, name),
                .dtype = field_dtype,
                .shape = shape_copy,
                .data = sf.bytes[start_file..end_file],
            });
            copied_tensors += 1;
            continue;
        }

        const rows = shape[0];
        const cols = shape[1];
        var raw_tensor = try sf.loadTensor(allocator, name);
        defer raw_tensor.deinit();
        const data = try raw_tensor.toF32Alloc(allocator);
        defer allocator.free(data);

        const layer = try quantizeHi4CalibratedLayer(
            allocator,
            oa,
            name,
            data,
            rows,
            cols,
            &collector,
            cfg.qad,
            cfg.act_order,
            cfg.damp,
        );
        const tensor = layer.tensor;
        try hessian_stats.append(oa, layer.stat);
        if (sqnr_samples.items.len < 4) {
            const decoded = try hi4.dequantizeHi4V2(allocator, &tensor, hi4.HI4_ROT, true);
            defer allocator.free(decoded);
            const db = try hi4_act_qad.sqnrDb(data, decoded);
            if (std.math.isFinite(db)) {
                try sqnr_samples.append(allocator, .{
                    .name = name,
                    .db = db,
                });
            }
        }
        var base: []const u8 = name;
        if (std.mem.endsWith(u8, base, ".weight")) base = base[0 .. base.len - ".weight".len];
        const field_set = try hi4.toTensorsHi4(oa, &tensor, base);
        try all_fields.appendSlice(oa, field_set.fields);

        qbytes = try std.math.add(u64, qbytes, try hi4.tensorSetPayloadBytes(&tensor));
        weights = try std.math.add(u64, weights, try std.math.mul(u64, @intCast(rows), @intCast(cols)));
        quantized_layers += 1;
        if (progress) |p| {
            const msg = try std.fmt.allocPrint(
                allocator,
                "quantized {s} [{d},{d}] (hi4 calibrated, group={d})",
                .{ name, rows, cols, hi4.HI4_GROUP },
            );
            defer allocator.free(msg);
            p.log(allocator, msg);
        }
    }
    if (quantized_layers == 0) return error.NoEligibleWeights;

    const actual_bpw = hi4.actualBpw(qbytes, weights);
    const act_fields = try hi4ActQadFields(oa, all_fields.items);
    var group_buf: [32]u8 = undefined;
    const group_str = try std.fmt.bufPrint(&group_buf, "{d}", .{hi4.HI4_GROUP});
    const metadata = hi4SafetensorsMetadata(
        calib.corpus_hash[0..],
        group_str,
        export_opts.calibrated,
        export_opts.gptq,
        act_order_applied,
        export_opts.qad,
        export_opts.activation_qad,
    );
    const dst = cfg.dst;
    const shard_budget: usize = if (cfg.shard_bytes) |sb| sb else blk: {
        const mb = std.math.cast(usize, cfg.max_shard_mb) orelse return error.InvalidConfig;
        const bytes = std.math.mul(usize, mb, 1024 * 1024) catch return error.InvalidConfig;
        if (bytes == 0) return error.InvalidConfig;
        break :blk bytes;
    };
    var total_payload: u64 = 0;
    for (all_fields.items) |f| {
        total_payload = try std.math.add(u64, total_payload, @intCast(f.data.len));
    }
    const use_sharded = cfg.shard_bytes != null or
        cfg.max_shard_mb < 4096 or
        total_payload > @as(u64, shard_budget);
    var shard_count: usize = 1;
    if (use_sharded) {
        try std.Io.Dir.cwd().createDirPath(io, dst);
        shard_count = blk: {
            var plan = try hi4_act_qad.writeTensorFieldsSafetensorsSharded(
                allocator,
                io,
                dst,
                act_fields,
                &metadata,
                shard_budget,
            );
            defer plan.deinit();
            break :blk plan.shardCount();
        };
    } else {
        const st_path = try pathJoin(allocator, dst, "model.safetensors");
        defer allocator.free(st_path);
        try hi4_act_qad.writeTensorFieldsSafetensors(
            allocator,
            io,
            st_path,
            act_fields,
            &metadata,
        );
    }

    var qcfg = try hi4_act_qad.buildQuantizationConfig(export_opts, actual_bpw);
    defer qcfg.deinit(allocator);
    const src_cfg_path = try pathJoin(allocator, cfg.src, "config.json");
    defer allocator.free(src_cfg_path);
    var src_cfg_bytes: []u8 = undefined;
    if (try pathIsFile(io, allocator, src_cfg_path)) {
        src_cfg_bytes = try readFileAlloc(io, allocator, src_cfg_path, 4 * 1024 * 1024);
    } else {
        src_cfg_bytes = try allocator.dupe(u8, "{}");
    }
    defer allocator.free(src_cfg_bytes);
    const merged_cfg_base = try hi4_act_qad.applyQuantizationConfigToConfigJson(
        allocator,
        src_cfg_bytes,
        qcfg,
    );
    defer allocator.free(merged_cfg_base);
    var merged_cfg_val = try parseJson(allocator, merged_cfg_base);
    defer merged_cfg_val.deinit(allocator);
    if (merged_cfg_val != .object) return error.InvalidConfigJson;
    const qc_ptr = merged_cfg_val.object.getPtr("quantization_config") orelse
        return error.InvalidConfigJson;
    if (qc_ptr.* != .object) return error.InvalidConfigJson;
    try jsonObjectPut(allocator, &qc_ptr.object, "act_order", .{ .boolean = act_order_applied });
    try jsonObjectPut(
        allocator,
        &qc_ptr.object,
        "hessian_stats",
        try hi4HessianStatsJson(allocator, hessian_stats.items),
    );
    const merged_cfg = try jsonToPrettyAlloc(allocator, &merged_cfg_val);
    defer allocator.free(merged_cfg);
    const out_cfg_path = try pathJoin(allocator, dst, "config.json");
    defer allocator.free(out_cfg_path);
    try atomicWriteFile(io, out_cfg_path, merged_cfg);

    const elapsed_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - start_ns)) / 1_000_000_000.0;
    const samples: ?[]const hi4_act_qad.SqnrSample = if (sqnr_samples.items.len > 0)
        sqnr_samples.items
    else
        null;
    var hi4_report = try hi4_act_qad.buildExportReportWithOptions(
        allocator,
        export_opts,
        quantized_layers,
        copied_tensors,
        weights,
        qbytes,
        elapsed_s,
        samples,
    );
    defer hi4_report.deinit(allocator);
    const report_base = try hi4_act_qad.exportReportToJson(allocator, hi4_report);
    defer allocator.free(report_base);
    var report_val = try parseJson(allocator, report_base);
    errdefer report_val.deinit(allocator);
    if (report_val != .object) return error.InvalidBackendReport;
    try jsonObjectPut(allocator, &report_val.object, "act_order", .{ .boolean = act_order_applied });
    try jsonObjectPut(
        allocator,
        &report_val.object,
        "hessian_stats",
        try hi4HessianStatsJson(allocator, hessian_stats.items),
    );
    try jsonObjectPut(allocator, &report_val.object, "actual_quant_bpw", .{ .float = actual_bpw });
    try jsonObjectPutString(allocator, &report_val.object, "format_version", FORMAT_VERSION_HI4);
    const report_json = try jsonToPrettyAlloc(allocator, &report_val);
    defer allocator.free(report_json);
    const report_path = try pathJoin(allocator, dst, hi4_act_qad.HI4_REPORT_FILENAME);
    defer allocator.free(report_path);
    try atomicWriteFile(io, report_path, report_json);
    if (progress) |p| {
        const msg = try std.fmt.allocPrint(
            allocator,
            "wrote {d} hi4 quantized tensors ({d} copied, {d} shards, {d:.3} bpw, calibrated)",
            .{ quantized_layers, copied_tensors, shard_count, actual_bpw },
        );
        defer allocator.free(msg);
        p.log(allocator, msg);
    }
    return report_val;
}

pub const QadModelOptions = struct {
    src: []const u8,
    dst: []const u8,
    calib: []const []const u8,
    steps: usize = 4,
    seq_len: usize = 64,
    eval_seqs: usize = 1,
    target_bpw: f64 = 2.75,
    lr_scale: ?f64 = null,
    lr_cb: f64 = 0.01,
    seed: u64 = 0,
    bootstrap_samples: usize = qad_eval.DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_block_tokens: usize = qad_eval.DEFAULT_BOOTSTRAP_BLOCK_TOKENS,
    bootstrap_seed: u64 = qad_eval.DEFAULT_BOOTSTRAP_SEED,
    report_path: ?[]const u8 = null,
};

fn qadDeleteFile(io: std.Io, path: []const u8) void {
    if (std.fs.path.isAbsolute(path)) {
        std.Io.Dir.deleteFileAbsolute(io, path) catch {};
    } else {
        std.Io.Dir.cwd().deleteFile(io, path) catch {};
    }
}

fn qadCreateFileForWrite(io: std.Io, path: []const u8) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) {
        return try std.Io.Dir.createFileAbsolute(io, path, .{ .read = true });
    }
    return try std.Io.Dir.cwd().createFile(io, path, .{ .read = true });
}

fn qadSortedWeightNames(allocator: std.mem.Allocator, cp: *Checkpoint) ![][]const u8 {
    const names = try allocator.alloc([]const u8, cp.weight_map.count());
    errdefer allocator.free(names);
    var i: usize = 0;
    var it = cp.weight_map.keyIterator();
    while (it.next()) |k| {
        names[i] = k.*;
        i += 1;
    }
    std.mem.sort([]const u8, names, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    return names;
}

fn qadProjectionPrefixes(
    arena_alloc: std.mem.Allocator,
    cfg: qad_model.Lfm3ModelConfig,
    expected_layers: usize,
) ![]const []const u8 {
    var list = std.ArrayList([]const u8).empty;
    for (0..cfg.num_layers) |li| {
        const kind = cfg.layer_kinds[li];
        if (kind == .conv) {
            try list.append(arena_alloc, try std.fmt.allocPrint(arena_alloc, "model.layers.{d}.conv.in_proj", .{li}));
            try list.append(arena_alloc, try std.fmt.allocPrint(arena_alloc, "model.layers.{d}.conv.out_proj", .{li}));
        } else {
            const suffixes = [_][]const u8{
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.gate_proj",
                "self_attn.o_proj",
            };
            for (suffixes) |suffix| {
                try list.append(arena_alloc, try std.fmt.allocPrint(arena_alloc, "model.layers.{d}.{s}", .{ li, suffix }));
            }
        }
        try list.append(arena_alloc, try std.fmt.allocPrint(arena_alloc, "model.layers.{d}.feed_forward.w1", .{li}));
        try list.append(arena_alloc, try std.fmt.allocPrint(arena_alloc, "model.layers.{d}.feed_forward.w3", .{li}));
        try list.append(arena_alloc, try std.fmt.allocPrint(arena_alloc, "model.layers.{d}.feed_forward.w2", .{li}));
    }
    if (list.items.len != expected_layers) return error.ProjectionLayerCountMismatch;
    return try list.toOwnedSlice(arena_alloc);
}

fn qadCollectBitstreamWords(
    allocator: std.mem.Allocator,
    io: std.Io,
    checkpoint_dir: []const u8,
    out: *std.ArrayList(u32),
) !void {
    var cp = try Checkpoint.open(allocator, io, checkpoint_dir);
    defer cp.deinit();
    const names = try qadSortedWeightNames(allocator, &cp);
    defer allocator.free(names);
    for (names) |name| {
        if (!std.mem.endsWith(u8, name, ".hi2v6_codes")) continue;
        const shard = cp.weight_map.get(name) orelse continue;
        const sf = try cp.getHandle(shard);
        const meta = sf.entries.get(name) orelse return error.TensorNotFound;
        if (meta.dtype != .i32 and meta.dtype != .u32) return error.InvalidHi2V6Codes;
        const header_len = std.mem.readInt(u64, sf.bytes[0..8], .little);
        const data_base = 8 + @as(usize, @intCast(header_len));
        const start = data_base + meta.data_start;
        const end = data_base + meta.data_end;
        if (end > sf.bytes.len or start > end or (end - start) % 4 != 0) return error.InvalidSafetensors;
        var off = start;
        while (off < end) : (off += 4) {
            try out.append(allocator, std.mem.readInt(u32, sf.bytes[off..][0..4], .little));
        }
    }
}

const QadExportStats = struct {
    actual_quant_bpw: f64,
    weights: u64,
    quant_bytes: u64,
};

fn qadWriteExportedModel(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_dir: []const u8,
    dst_dir: []const u8,
    proj_names: []const []const u8,
    exported: *const qad_run.ModelExport,
) !QadExportStats {
    var cp = try Checkpoint.open(allocator, io, src_dir);
    defer cp.deinit();
    const names = try qadSortedWeightNames(allocator, &cp);
    defer allocator.free(names);
    var pmap = std.StringHashMap(usize).init(allocator);
    defer pmap.deinit();
    for (proj_names, 0..) |prefix, idx| {
        if (idx >= exported.layers.len) return error.ProjectionLayerCountMismatch;
        try pmap.put(prefix, idx);
    }
    var fields = std.ArrayList(sw.Field).empty;
    defer fields.deinit(allocator);
    var quant_bytes: u64 = 0;
    for (names) |name| {
        const shard = cp.weight_map.get(name) orelse continue;
        const sf = try cp.getHandle(shard);
        const meta = sf.entries.get(name) orelse return error.TensorNotFound;
        const header_len = std.mem.readInt(u64, sf.bytes[0..8], .little);
        const data_base = 8 + @as(usize, @intCast(header_len));
        const start = data_base + meta.data_start;
        const end = data_base + meta.data_end;
        if (end > sf.bytes.len or start > end) return error.InvalidSafetensors;
        if (std.mem.endsWith(u8, name, ".hi2v6_codes") or
            std.mem.endsWith(u8, name, ".hi2v6_tile_code_id") or
            std.mem.endsWith(u8, name, ".hi2v6_row_scale"))
        {
            quant_bytes += @intCast(end - start);
        }
        const row_scale_suffix = ".hi2v6_row_scale";
        if (std.mem.endsWith(u8, name, row_scale_suffix)) {
            const prefix = name[0 .. name.len - row_scale_suffix.len];
            const idx = pmap.get(prefix) orelse return error.UnexpectedRowScaleTensor;
            const layer = exported.layers[idx];
            if (meta.dtype != .f32) return error.InvalidHi2V6RowScale;
            if (meta.shape.len != 1 or meta.shape[0] != layer.rows) return error.InvalidHi2V6RowScale;
            if (layer.effective_row_scale.len != layer.rows) return error.InvalidLayerShape;
            try fields.append(allocator, .{
                .name = name,
                .dtype = "F32",
                .shape = meta.shape,
                .data = std.mem.sliceAsBytes(layer.effective_row_scale),
            });
        } else {
            const dtype_name = if (meta.dtype == .u32 and std.mem.endsWith(u8, name, ".hi2v6_codes"))
                "I32"
            else
                meta.dtype.name();
            try fields.append(allocator, .{
                .name = name,
                .dtype = dtype_name,
                .shape = meta.shape,
                .data = sf.bytes[start..end],
            });
        }
    }
    const out_st = try pathJoin(allocator, dst_dir, "model.safetensors");
    defer allocator.free(out_st);
    try sw.write(allocator, io, out_st, fields.items);
    var weights: u64 = 0;
    for (exported.layers) |layer| {
        const n = std.math.mul(u64, @intCast(layer.rows), @intCast(layer.cols)) catch return error.ShapeOverflow;
        weights += n;
    }
    const actual_bpw: f64 = if (weights > 0)
        @as(f64, @floatFromInt(quant_bytes)) * 8.0 / @as(f64, @floatFromInt(weights))
    else
        0.0;
    return .{ .actual_quant_bpw = actual_bpw, .weights = weights, .quant_bytes = quant_bytes };
}

fn qadWriteManifest(
    allocator: std.mem.Allocator,
    io: std.Io,
    dst_dir: []const u8,
    proj_names: []const []const u8,
    exported: *const qad_run.ModelExport,
) !bool {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fields = std.ArrayList(sw.Field).empty;
    defer fields.deinit(allocator);
    for (proj_names, 0..) |prefix, idx| {
        if (idx >= exported.layers.len) return error.ProjectionLayerCountMismatch;
        const layer = exported.layers[idx];
        if (layer.lut) |lut| {
            const shape = try a.alloc(usize, 1);
            shape[0] = lut.len;
            try fields.append(allocator, .{
                .name = try std.fmt.allocPrint(a, "{s}.hi2v6_qad_lut", .{prefix}),
                .dtype = "F32",
                .shape = shape,
                .data = std.mem.sliceAsBytes(lut),
            });
        }
        const shape = try a.alloc(usize, 1);
        shape[0] = layer.scale_mult.len;
        try fields.append(allocator, .{
            .name = try std.fmt.allocPrint(a, "{s}.hi2v6_qad_scale_mult", .{prefix}),
            .dtype = "F32",
            .shape = shape,
            .data = std.mem.sliceAsBytes(layer.scale_mult),
        });
    }
    if (fields.items.len == 0) return false;
    const manifest_path = try pathJoin(allocator, dst_dir, "qad_manifest.safetensors");
    defer allocator.free(manifest_path);
    try sw.write(allocator, io, manifest_path, fields.items);
    return true;
}

fn qadWriteUpdatedConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_dir: []const u8,
    dst_dir: []const u8,
    steps: usize,
    seq_len: usize,
    calibration_tokens: usize,
) !void {
    const src_cfg_path = try pathJoin(allocator, src_dir, "config.json");
    defer allocator.free(src_cfg_path);
    var cfg_val = try readJsonFile(allocator, io, src_cfg_path, 4 * 1024 * 1024);
    defer cfg_val.deinit(allocator);
    if (cfg_val != .object) return error.InvalidModelConfig;
    if (cfg_val.object.getPtr("quantization_config")) |q| {
        if (q.* != .object) return error.InvalidModelConfig;
    } else {
        var qobj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = qobj };
            tmp.deinit(allocator);
        }
        try jsonObjectPut(allocator, &cfg_val.object, "quantization_config", .{ .object = qobj });
        qobj = JsonObject.empty;
    }
    const qcfg = cfg_val.object.getPtr("quantization_config").?;
    try jsonObjectPut(allocator, &qcfg.object, "qad", .{ .boolean = true });
    try jsonObjectPut(allocator, &qcfg.object, "qad_model", .{ .boolean = true });
    try jsonObjectPut(allocator, &qcfg.object, "qad_steps", .{ .integer = @intCast(steps) });
    try jsonObjectPut(allocator, &qcfg.object, "qad_seq_len", .{ .integer = @intCast(seq_len) });
    try jsonObjectPut(allocator, &qcfg.object, "qad_calibration_tokens", .{ .integer = @intCast(calibration_tokens) });
    try jsonObjectPutString(allocator, &qcfg.object, "qad_report", "qad_report.json");
    try jsonObjectPutString(allocator, &qcfg.object, "qad_gate_report", "qad_gate.json");
    const out_cfg_path = try pathJoin(allocator, dst_dir, "config.json");
    defer allocator.free(out_cfg_path);
    try atomicWriteJson(allocator, io, out_cfg_path, &cfg_val);
}

fn qadCopyTokenizer(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_dir: []const u8,
    dst_dir: []const u8,
) !void {
    const src_tok = try pathJoin(allocator, src_dir, "tokenizer.json");
    defer allocator.free(src_tok);
    if (!try pathIsFile(io, allocator, src_tok)) return error.MissingLfm3Tokenizer;
    const bytes = try readFileAlloc(io, allocator, src_tok, 512 * 1024 * 1024);
    defer allocator.free(bytes);
    const dst_tok = try pathJoin(allocator, dst_dir, "tokenizer.json");
    defer allocator.free(dst_tok);
    try atomicWriteFile(io, dst_tok, bytes);
}

fn qadComputeLogSoftmaxRows(logits: []const f32, logp_out: []f32, rows: usize, vocab: usize) !void {
    if (logits.len != rows * vocab or logp_out.len != rows * vocab) return error.InvalidCalibrationShape;
    for (0..rows) |r| {
        const row = logits[r * vocab ..][0..vocab];
        const out_row = logp_out[r * vocab ..][0..vocab];
        var max_v: f32 = row[0];
        if (!std.math.isFinite(max_v)) return error.NonFiniteLogits;
        for (row[1..]) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteLogits;
            if (v > max_v) max_v = v;
        }
        const max_f: f64 = @floatCast(max_v);
        var sum: f64 = 0.0;
        for (row) |v| sum += @exp(@as(f64, @floatCast(v)) - max_f);
        if (!(sum > 0.0) or !std.math.isFinite(sum)) return error.NonFiniteLogits;
        const lse = max_f + @log(sum);
        for (row, 0..) |v, c| {
            out_row[c] = @floatCast(@as(f64, @floatCast(v)) - lse);
        }
    }
}

pub fn runQadModel(
    allocator: std.mem.Allocator,
    io: std.Io,
    opts: *const QadModelOptions,
    progress: ?*Progress,
) !JsonValue {
    if (opts.calib.len == 0) return error.QadCalibrationRequired;
    if (opts.steps == 0) return error.QadStepsRequired;
    if (opts.seq_len < 2) return error.InvalidQadSeqLen;
    if (opts.eval_seqs == 0) return error.InvalidQadEvalSeqs;
    if (!std.math.isFinite(opts.target_bpw) or opts.target_bpw < 1.5 or opts.target_bpw > 8.0) {
        return error.InvalidConfig;
    }
    if (!std.math.isFinite(opts.lr_cb) or opts.lr_cb < 0.0) return error.InvalidConfig;
    if (opts.lr_scale) |lr| {
        if (!std.math.isFinite(lr) or lr < 0.0) return error.InvalidConfig;
    }
    if (opts.bootstrap_samples == 0) return error.InvalidBootstrapOptions;
    for (opts.calib) |path| {
        if (!hi4IsCorpusTextPath(path)) return error.QadCalibrationCorpusRequired;
        if (!try pathIsFile(io, allocator, path)) return error.CalibrationFileNotFound;
    }

    var lfm = try qad_model.load(allocator, io, opts.src);
    defer lfm.deinit();
    if (lfm.kind != .hi2_v6) return error.NotQuantizedHi2V6Checkpoint;
    const vocab = lfm.cfg.vocab_size;
    if (vocab == 0) return error.InvalidModelConfig;
    const expected_projs = blk: {
        var n: usize = 0;
        for (lfm.cfg.layer_kinds) |k| n += if (k == .conv) 5 else 8;
        break :blk n;
    };
    if (lfm.model().layers.len != expected_projs) return error.LayerCountMismatch;

    const tok_path = try pathJoin(allocator, opts.src, "tokenizer.json");
    defer allocator.free(tok_path);
    if (!try pathIsFile(io, allocator, tok_path)) return error.MissingLfm3Tokenizer;
    var corpus = try lfm3_feed.tokenizeCorpusFiles(allocator, io, tok_path, opts.calib, 0);
    defer corpus.deinit();

    const min_tokens = qad_run.QAD_MIN_CALIB_TOKENS_DENSE;
    if (corpus.tokens.len < min_tokens) return error.InsufficientCalibrationTokens;
    const window_count = corpus.tokens.len / opts.seq_len;
    if (window_count == 0) return error.InsufficientCalibrationTokens;
    const total_window_tokens = std.math.mul(usize, window_count, opts.seq_len) catch return error.InsufficientCalibrationTokens;
    if (total_window_tokens < min_tokens) return error.InsufficientCalibrationTokens;
    const eval_windows = @min(opts.eval_seqs, window_count);
    if (eval_windows == 0) return error.InsufficientCalibrationTokens;
    const eval_start = window_count - eval_windows;
    const eval_rows_per_window = opts.seq_len - 1;
    const eval_rows = std.math.mul(usize, eval_windows, eval_rows_per_window) catch return error.InvalidCalibrationShape;
    const eval_logit_count = std.math.mul(usize, eval_rows, vocab) catch return error.InvalidCalibrationShape;

    try std.Io.Dir.cwd().createDirPath(io, opts.dst);
    const logp_path = try pathJoin(allocator, opts.dst, ".qad_teacher_logp.tmp");
    defer allocator.free(logp_path);
    qadDeleteFile(io, logp_path);
    const logp_count = std.math.mul(usize, total_window_tokens, vocab) catch return error.InvalidCalibrationShape;
    const logp_bytes = std.math.mul(usize, logp_count, @sizeOf(f32)) catch return error.InvalidCalibrationShape;
    const logp_file = try qadCreateFileForWrite(io, logp_path);
    defer logp_file.close(io);
    defer qadDeleteFile(io, logp_path);
    try logp_file.setLength(io, @intCast(logp_bytes));
    const mapped = try std.posix.mmap(
        null,
        logp_bytes,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .SHARED },
        logp_file.handle,
        0,
    );
    defer std.posix.munmap(mapped);
    const teacher_logp: []f32 = @as([*]f32, @ptrCast(@alignCast(mapped.ptr)))[0..logp_count];

    var selected = try allocator.alloc(bool, window_count);
    defer allocator.free(selected);
    @memset(selected, false);
    for (0..opts.steps) |step_idx| {
        const wi = qad_run.selectWindowIndex(step_idx, window_count, opts.seed);
        selected[wi] = true;
    }
    var eval_sel = try allocator.alloc(bool, window_count);
    defer allocator.free(eval_sel);
    @memset(eval_sel, false);
    for (eval_start..window_count) |wi| eval_sel[wi] = true;

    const dense_logits = try allocator.alloc(f32, opts.seq_len * vocab);
    defer allocator.free(dense_logits);
    const qad_logits = try allocator.alloc(f32, opts.seq_len * vocab);
    defer allocator.free(qad_logits);
    const base_logits = try allocator.alloc(f32, eval_logit_count);
    defer allocator.free(base_logits);
    const off_logits = try allocator.alloc(f32, eval_logit_count);
    defer allocator.free(off_logits);
    const on_logits = try allocator.alloc(f32, eval_logit_count);
    defer allocator.free(on_logits);
    const targets = try allocator.alloc(u32, eval_rows);
    defer allocator.free(targets);

    var teacher_windows_computed: usize = 0;
    var eval_windows_computed: usize = 0;
    for (0..window_count) |wi| {
        const need_dense = selected[wi] or eval_sel[wi];
        if (!need_dense) continue;
        const wtoks = corpus.tokens[wi * opts.seq_len ..][0..opts.seq_len];
        try lfm.forwardDenseLogits(wtoks, dense_logits);
        if (selected[wi]) {
            const l_start = wi * opts.seq_len * vocab;
            const l_len = opts.seq_len * vocab;
            try qadComputeLogSoftmaxRows(dense_logits, teacher_logp[l_start..][0..l_len], opts.seq_len, vocab);
            teacher_windows_computed += 1;
        }
        if (eval_sel[wi]) {
            const eidx = wi - eval_start;
            const row_base = eidx * eval_rows_per_window;
            const copy_len = eval_rows_per_window * vocab;
            @memcpy(base_logits[row_base * vocab ..][0..copy_len], dense_logits[0..copy_len]);
            for (0..eval_rows_per_window) |r| targets[row_base + r] = wtoks[r + 1];
            try lfm.forwardQadLogits(wtoks, qad_logits);
            @memcpy(off_logits[row_base * vocab ..][0..copy_len], qad_logits[0..copy_len]);
            eval_windows_computed += 1;
        }
    }
    if (progress) |p| {
        const msg = try std.fmt.allocPrint(allocator, "qad-model: tokenized {d} tokens, {d} windows (seq_len={d}), teacher windows={d}", .{ corpus.tokens.len, window_count, opts.seq_len, teacher_windows_computed });
        defer allocator.free(msg);
        p.log(allocator, msg);
    }

    const run_report_path = try pathJoin(allocator, opts.dst, "qad_run.json");
    defer allocator.free(run_report_path);
    const run_cfg = qad_run.RunConfig{
        .target_bpw = opts.target_bpw,
        .steps = opts.steps,
        .lr_scale = opts.lr_scale,
        .lr_cb = opts.lr_cb,
        .seed = opts.seed,
        .report_path = run_report_path,
    };
    const cal = qad_run.Calibration{
        .tokens = corpus.tokens[0..total_window_tokens],
        .teacher_logp = teacher_logp,
        .vocab = vocab,
        .seq_len = opts.seq_len,
        .min_tokens = min_tokens,
        .seed = 0,
    };
    var outcome = try qad_run.runQad(allocator, io, lfm.model(), lfm.engine(), cal, run_cfg, .{});
    defer outcome.deinit();
    if (!outcome.report.bitstream_preserved) return error.QadBitstreamNotPreserved;
    if (outcome.report.completed_steps != opts.steps) return error.QadStepsIncomplete;
    if (outcome.report.layer_count != expected_projs) return error.LayerCountMismatch;

    for (0..eval_windows) |eidx| {
        const wi = eval_start + eidx;
        const wtoks = corpus.tokens[wi * opts.seq_len ..][0..opts.seq_len];
        try lfm.forwardQadLogits(wtoks, qad_logits);
        const copy_len = eval_rows_per_window * vocab;
        const row_base = eidx * eval_rows_per_window;
        @memcpy(on_logits[row_base * vocab ..][0..copy_len], qad_logits[0..copy_len]);
    }

    var name_arena = std.heap.ArenaAllocator.init(allocator);
    defer name_arena.deinit();
    const proj_names = try qadProjectionPrefixes(name_arena.allocator(), lfm.cfg, outcome.model_export.layers.len);
    for (proj_names, 0..) |_, idx| {
        const le = outcome.model_export.layers[idx];
        if (le.effective_row_scale.len != le.rows or le.scale_mult.len != le.rows) return error.InvalidLayerShape;
    }

    const export_stats = try qadWriteExportedModel(allocator, io, opts.src, opts.dst, proj_names, &outcome.model_export);
    const manifest_written = try qadWriteManifest(allocator, io, opts.dst, proj_names, &outcome.model_export);
    try qadWriteUpdatedConfig(allocator, io, opts.src, opts.dst, opts.steps, opts.seq_len, total_window_tokens);
    try qadCopyTokenizer(allocator, io, opts.src, opts.dst);

    var before_words = std.ArrayList(u32).empty;
    defer before_words.deinit(allocator);
    var after_words = std.ArrayList(u32).empty;
    defer after_words.deinit(allocator);
    try qadCollectBitstreamWords(allocator, io, opts.src, &before_words);
    try qadCollectBitstreamWords(allocator, io, opts.dst, &after_words);
    const bitstream = try qad_eval.verifyBitstreamInvariance(before_words.items, after_words.items);
    if (!bitstream.invariant) return error.QadExportBitstreamChanged;

    var reloaded = try qad_model.load(allocator, io, opts.dst);
    defer reloaded.deinit();
    if (reloaded.kind != .hi2_v6) return error.ExportedCheckpointNotHi2V6;
    if (reloaded.model().layers.len != outcome.model_export.layers.len) return error.ExportedLayerCountMismatch;
    for (outcome.model_export.layers, 0..) |le, idx| {
        const rl = reloaded.model().layers[idx];
        if (rl.rows != le.rows or rl.cols != le.cols) return error.ExportedLayerShapeMismatch;
        for (rl.row_scale, le.effective_row_scale) |a, b| {
            const diff = @abs(a - b);
            if (diff > 1e-7 * @max(@as(f32, 1.0), @max(@abs(a), @abs(b)))) return error.ExportedRowScaleMismatch;
        }
        if (!std.mem.eql(i8, lfm.model().layers[idx].codes, rl.codes)) return error.ExportedCodeMismatch;
    }
    const probe_n = @min(total_window_tokens, @min(opts.seq_len, 4));
    const probe_tokens = corpus.tokens[0..probe_n];
    const probe_logits = try allocator.alloc(f32, probe_n * vocab);
    defer allocator.free(probe_logits);
    try reloaded.forwardQadLogits(probe_tokens, probe_logits);
    if (!qad_run.isFiniteSlice(probe_logits)) return error.ExportedReloadNonFinite;

    const layer_scores: []const qad_eval.LayerScore = &.{};
    const gate_opts = qad_eval.GateOptions{
        .bootstrap = .{
            .samples = opts.bootstrap_samples,
            .block_tokens = opts.bootstrap_block_tokens,
            .seed = opts.bootstrap_seed,
        },
    };
    var gate_report = try qad_eval.evaluateQadGate(
        allocator,
        base_logits,
        off_logits,
        on_logits,
        .{ .rows = eval_rows, .vocab = vocab },
        targets,
        layer_scores,
        bitstream,
        gate_opts,
    );
    defer gate_report.deinit(allocator);

    const gate_json = try qad_eval.renderGateReportJson(allocator, gate_report);
    defer allocator.free(gate_json);
    const gate_path = try pathJoin(allocator, opts.dst, "qad_gate.json");
    defer allocator.free(gate_path);
    try atomicWriteFile(io, gate_path, gate_json);
    var gate_val = try parseJson(allocator, gate_json);
    defer gate_val.deinit(allocator);
    var run_val = try readJsonFile(allocator, io, run_report_path, 4 * 1024 * 1024);
    defer run_val.deinit(allocator);

    var report_val = JsonValue{ .object = JsonObject.empty };
    errdefer report_val.deinit(allocator);
    try jsonObjectPutString(allocator, &report_val.object, "schema", "hi2.qad_model.report.v1");
    try jsonObjectPutString(allocator, &report_val.object, "format_version", "qad");
    try jsonObjectPutString(allocator, &report_val.object, "model_type", "lfm3");
    try jsonObjectPutString(allocator, &report_val.object, "checkpoint_kind", "hi2_v6");
    try jsonObjectPutString(allocator, &report_val.object, "source_checkpoint", opts.src);
    try jsonObjectPutString(allocator, &report_val.object, "output_checkpoint", opts.dst);
    {
        var git = gate_val.object.iterator();
        while (git.next()) |entry| {
            if (std.mem.eql(u8, entry.key_ptr.*, "schema")) {
                try jsonObjectPut(allocator, &report_val.object, "gate_schema", try cloneJson(allocator, entry.value_ptr));
            } else {
                try jsonObjectPut(allocator, &report_val.object, entry.key_ptr.*, try cloneJson(allocator, entry.value_ptr));
            }
        }
    }
    try jsonObjectPut(allocator, &report_val.object, "qad_run", try cloneJson(allocator, &run_val));
    try jsonObjectPut(allocator, &report_val.object, "gate_report_file", try jsonString(allocator, "qad_gate.json"));
    try jsonObjectPut(allocator, &report_val.object, "run_report_file", try jsonString(allocator, "qad_run.json"));
    try jsonObjectPut(allocator, &report_val.object, "qad", .{ .boolean = true });
    try jsonObjectPut(allocator, &report_val.object, "qad_model", .{ .boolean = true });
    try jsonObjectPut(allocator, &report_val.object, "steps", .{ .integer = @intCast(opts.steps) });
    try jsonObjectPut(allocator, &report_val.object, "completed_steps", .{ .integer = @intCast(outcome.report.completed_steps) });
    try jsonObjectPut(allocator, &report_val.object, "layer_count", .{ .integer = @intCast(outcome.model_export.layers.len) });
    try jsonObjectPut(allocator, &report_val.object, "calibration_tokens", .{ .integer = @intCast(total_window_tokens) });
    try jsonObjectPut(allocator, &report_val.object, "calibration_windows", .{ .integer = @intCast(window_count) });
    try jsonObjectPut(allocator, &report_val.object, "quantized_layers", .{ .integer = @intCast(outcome.model_export.layers.len) });
    try jsonObjectPut(allocator, &report_val.object, "actual_quant_bpw", .{ .float = export_stats.actual_quant_bpw });
    try jsonObjectPut(allocator, &report_val.object, "weights", .{ .integer = @intCast(export_stats.weights) });
    try jsonObjectPut(allocator, &report_val.object, "qad_gate_passed", .{ .boolean = gate_report.passed });
    try jsonObjectPut(allocator, &report_val.object, "bitstream_preserved", .{ .boolean = outcome.report.bitstream_preserved and bitstream.invariant });
    {
        var cal_obj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = cal_obj };
            tmp.deinit(allocator);
        }
        try jsonObjectPut(allocator, &cal_obj, "files", .{ .integer = @intCast(corpus.file_count) });
        try jsonObjectPutString(allocator, &cal_obj, "corpus_hash", &corpus.hash);
        try jsonObjectPut(allocator, &cal_obj, "tokenized_tokens", .{ .integer = @intCast(corpus.tokens.len) });
        try jsonObjectPut(allocator, &cal_obj, "window_tokens", .{ .integer = @intCast(total_window_tokens) });
        try jsonObjectPut(allocator, &cal_obj, "windows", .{ .integer = @intCast(window_count) });
        try jsonObjectPut(allocator, &cal_obj, "window_len", .{ .integer = @intCast(opts.seq_len) });
        try jsonObjectPut(allocator, &cal_obj, "minimum_tokens", .{ .integer = @intCast(min_tokens) });
        try jsonObjectPut(allocator, &cal_obj, "eval_windows", .{ .integer = @intCast(eval_windows) });
        try jsonObjectPut(allocator, &cal_obj, "teacher_logp_windows_computed", .{ .integer = @intCast(teacher_windows_computed) });
        const eval_arr = try allocator.alloc(JsonValue, eval_windows);
        for (0..eval_windows) |i| eval_arr[i] = .{ .integer = @intCast(eval_start + i) };
        try jsonObjectPut(allocator, &cal_obj, "eval_window_indices", .{ .array = eval_arr });
        try jsonObjectPut(allocator, &report_val.object, "calibration", .{ .object = cal_obj });
        cal_obj = JsonObject.empty;
    }
    {
        var exp_obj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = exp_obj };
            tmp.deinit(allocator);
        }
        try jsonObjectPutString(allocator, &exp_obj, "checkpoint_dir", opts.dst);
        try jsonObjectPutString(allocator, &exp_obj, "model_file", "model.safetensors");
        try jsonObjectPutString(allocator, &exp_obj, "config_file", "config.json");
        try jsonObjectPutString(allocator, &exp_obj, "tokenizer_file", "tokenizer.json");
        try jsonObjectPutString(allocator, &exp_obj, "manifest_file", if (manifest_written) "qad_manifest.safetensors" else "none");
        try jsonObjectPut(allocator, &exp_obj, "manifest_written", .{ .boolean = manifest_written });
        try jsonObjectPut(allocator, &exp_obj, "reloaded", .{ .boolean = true });
        try jsonObjectPut(allocator, &exp_obj, "reloaded_layers", .{ .integer = @intCast(reloaded.model().layers.len) });
        try jsonObjectPut(allocator, &exp_obj, "reloaded_forward_finite", .{ .boolean = true });
        try jsonObjectPut(allocator, &exp_obj, "bitstream_words", .{ .integer = @intCast(bitstream.words) });
        try jsonObjectPut(allocator, &exp_obj, "bitstream_checksum_before", .{ .integer = bitstream.checksum_before });
        try jsonObjectPut(allocator, &exp_obj, "bitstream_checksum_after", .{ .integer = bitstream.checksum_after });
        try jsonObjectPut(allocator, &exp_obj, "codes_preserved", .{ .boolean = true });
        try jsonObjectPut(allocator, &exp_obj, "row_scales_updated", .{ .boolean = true });
        try jsonObjectPut(allocator, &exp_obj, "lut_manifest_saved", .{ .boolean = manifest_written });
        try jsonObjectPut(allocator, &report_val.object, "export", .{ .object = exp_obj });
        exp_obj = JsonObject.empty;
    }

    const report_path = try pathJoin(allocator, opts.dst, "qad_report.json");
    defer allocator.free(report_path);
    try atomicWriteJson(allocator, io, report_path, &report_val);
    if (opts.report_path) |rp| {
        if (!std.mem.eql(u8, rp, report_path)) {
            try atomicWriteJson(allocator, io, rp, &report_val);
        }
    }
    if (progress) |p| {
        const msg = try std.fmt.allocPrint(allocator, "qad-model: wrote {s} (layers={d}, steps={d}, gate_pass={})", .{ opts.dst, outcome.model_export.layers.len, opts.steps, gate_report.passed });
        defer allocator.free(msg);
        p.log(allocator, msg);
    }
    return report_val;
}

fn quantizeRunBackendQad(
    allocator: std.mem.Allocator,
    io: std.Io,
    resolved: *const ResolvedConfig,
    progress: ?*Progress,
) !JsonValue {
    const cfg = &resolved.config;
    const calib_paths = cfg.calib orelse return error.QadCalibrationRequired;
    if (calib_paths.len == 0) return error.QadCalibrationRequired;
    const steps_i = if (cfg.qad_steps_explicit or cfg.qad_steps != 200) cfg.qad_steps else @as(i64, 4);
    const seq_len_i = if (cfg.seq_len_explicit or cfg.seq_len != 2048) cfg.seq_len else @as(i64, 64);
    const eval_seqs_i = if (cfg.eval_seqs_explicit or cfg.eval_seqs != 8) cfg.eval_seqs else @as(i64, 1);
    const target_bpw = if (cfg.target_bpw_explicit or cfg.target_bpw != 3.5) cfg.target_bpw else 2.75;
    const lr_cb = if (cfg.qad_lr_cb_explicit or cfg.qad_lr_cb != 0.005) cfg.qad_lr_cb else 0.01;
    if (steps_i <= 0 or seq_len_i < 2 or eval_seqs_i <= 0) return error.InvalidConfig;
    if (cfg.seed < 0) return error.InvalidConfig;
    const opts = QadModelOptions{
        .src = cfg.src,
        .dst = cfg.dst,
        .calib = calib_paths,
        .steps = @intCast(steps_i),
        .seq_len = @intCast(seq_len_i),
        .eval_seqs = @intCast(eval_seqs_i),
        .target_bpw = target_bpw,
        .lr_scale = cfg.qad_lr_scale,
        .lr_cb = lr_cb,
        .seed = @intCast(cfg.seed),
    };
    return try runQadModel(allocator, io, &opts, progress);
}

fn markPackedBindingConsumed(consumed: *std.StringHashMap(void), binding: *const dsv.MatrixBinding) !void {
    try consumed.put(binding.weight_name, {});
    if (binding.scale_name) |name| try consumed.put(name, {});
    if (binding.amax_name) |name| try consumed.put(name, {});
    if (binding.denominator_name) |name| try consumed.put(name, {});
    if (binding.global_scale_name) |name| try consumed.put(name, {});
}

fn v6AppendRawTensor(
    oa: std.mem.Allocator,
    out_fields: *std.ArrayList(QuantOutTensor),
    name: []const u8,
    dtype: DType,
    shape: []const usize,
    data: []const u8,
) !void {
    const dtype_name = dtype.name();
    if (!sw.supportsDType(dtype_name)) return error.UnsupportedSourceDType;
    try out_fields.append(oa, .{
        .name = name,
        .dtype = dtype,
        .shape = shape,
        .data = data,
    });
}

fn v6AppendTensorReport(
    allocator: std.mem.Allocator,
    tensor_reports: *std.ArrayList(JsonValue),
    cfg: *const RunConfig,
    codec: codecs_extra.Codec,
    name: []const u8,
    stats: QuantTensorStats,
) !void {
    var item = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = item };
        tmp.deinit(allocator);
    }
    try jsonObjectPutString(allocator, &item, "name", name);
    try jsonObjectPut(allocator, &item, "rows", .{ .integer = @intCast(stats.rows) });
    try jsonObjectPut(allocator, &item, "cols", .{ .integer = @intCast(stats.cols) });
    try jsonObjectPut(allocator, &item, "codec_id", .{ .integer = @intCast(codec.code_id) });
    try jsonObjectPut(allocator, &item, "weights", .{ .integer = @intCast(stats.weights) });
    if (quantSqnrDb(stats.sumsq, stats.sumerr)) |q| {
        try jsonObjectPut(allocator, &item, "sqnr_db", .{ .float = q });
    } else {
        try jsonObjectPut(allocator, &item, "sqnr_db", .null);
    }
    if (cfg.qad) {
        try jsonObjectPut(allocator, &item, "qad", .{ .boolean = stats.qad_ran });
        if (stats.qad_ran) {
            try jsonObjectPutString(allocator, &item, "qad_objective", stats.qad_objective orelse QUANT_QAD_OBJECTIVE);
            if (stats.qad_sqnr_delta_db) |d| {
                try jsonObjectPut(allocator, &item, "qad_sqnr_delta_db", .{ .float = d });
            } else {
                try jsonObjectPut(allocator, &item, "qad_sqnr_delta_db", .null);
            }
        } else {
            try jsonObjectPutString(allocator, &item, "qad_reason", stats.qad_reason orelse "unsupported_tensor");
        }
    }
    try tensor_reports.append(allocator, .{ .object = item });
    item = JsonObject.empty;
}

fn quantizeRunBackendExecute(
    _: ?*anyopaque,
    allocator: std.mem.Allocator,
    io: std.Io,
    resolved: *const ResolvedConfig,
    _: ?[]const u8,
    _: []const u8,
    _: []const u8,
    progress: ?*Progress,
) anyerror!JsonValue {
    const cfg = &resolved.config;
    if ((cfg.text_only or cfg.exclude_tensors != null) and
        !std.mem.eql(u8, cfg.format_version, "6.2"))
    {
        return error.TextOnlyRequiresHi2V62;
    }
    if (std.mem.eql(u8, cfg.format_version, "qad")) {
        return quantizeRunBackendQad(allocator, io, resolved, progress);
    }
    if (std.mem.eql(u8, cfg.format_version, FORMAT_VERSION_HI4)) {
        return quantizeRunBackendHi4(allocator, io, resolved, progress);
    }
    if (!std.mem.eql(u8, cfg.format_version, "6.2")) return error.UnsupportedFormatVersion;
    if (resolved.input_facts.fused_expert_tensors != 0) return error.UnsupportedFusedExpertQuantize;
    if (cfg.rot_in != 128) return error.UnsupportedRotationForQuantize;
    if (!std.mem.eql(u8, cfg.row_table_quant, "none")) return error.UnsupportedRowTableQuantize;
    const codec = quantSelectCodec(cfg.target_bpw);
    const blk_k: usize = if (cfg.blk_k) |v| @intCast(v) else 0;

    var out_arena = std.heap.ArenaAllocator.init(allocator);
    defer out_arena.deinit();
    const oa = out_arena.allocator();
    var out_fields = std.ArrayList(QuantOutTensor).empty;
    defer out_fields.deinit(oa);
    var used_codecs = std.StringHashMap(void).init(allocator);
    defer used_codecs.deinit();
    try used_codecs.put(codec.name, {});

    var cp = try Checkpoint.open(allocator, io, cfg.src);
    defer cp.deinit();

    var include_re: ?Regex = null;
    defer if (include_re) |*r| r.deinit();
    if (cfg.include) |pat| {
        if (pat.len > 0) include_re = Regex.compile(allocator, pat) catch return error.InvalidRegex;
    }
    var exclude_re = Regex.compile(allocator, cfg.exclude) catch return error.InvalidRegex;
    defer exclude_re.deinit();
    var hard_v6 = Regex.compile(allocator, HARD_EXCLUDE_V6) catch return error.InvalidRegex;
    defer hard_v6.deinit();
    var plain6_re: ?Regex = null;
    defer if (plain6_re) |*r| r.deinit();
    if (cfg.plain6_include) |pat| {
        if (pat.len > 0) plain6_re = Regex.compile(allocator, pat) catch return error.InvalidRegex;
    }
    var tier6_re: ?Regex = null;
    defer if (tier6_re) |*r| r.deinit();
    if (cfg.tier6_include) |pat| {
        if (pat.len > 0) tier6_re = Regex.compile(allocator, pat) catch return error.InvalidRegex;
    }
    var plain8_re: ?Regex = null;
    defer if (plain8_re) |*r| r.deinit();
    if (cfg.plain8_include) |pat| {
        if (pat.len > 0) plain8_re = Regex.compile(allocator, pat) catch return error.InvalidRegex;
    }
    var row_table_re: ?Regex = null;
    defer if (row_table_re) |*r| r.deinit();
    const rt_pat = cfg.row_table_include orelse DEFAULT_ROW_TABLE_INCLUDE;
    row_table_re = Regex.compile(allocator, rt_pat) catch return error.InvalidRegex;
    var drop_filter = try DropFilter.compile(allocator, cfg.text_only, cfg.exclude_tensors);
    defer drop_filter.deinit();

    const packed_mode = if (!drop_filter.active()) try checkpointLooksPacked(allocator, &cp) else false;
    var packed_opt: ?PackedMatrices = null;
    defer if (packed_opt) |*pm| pm.deinit();

    const names = try allocator.alloc([]const u8, cp.weight_map.count());
    defer allocator.free(names);
    var ni: usize = 0;
    var name_it = cp.weight_map.keyIterator();
    while (name_it.next()) |k| {
        names[ni] = k.*;
        ni += 1;
    }
    std.mem.sort([]const u8, names, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);

    var tensor_reports = std.ArrayList(JsonValue).empty;
    errdefer {
        for (tensor_reports.items) |*v| v.deinit(allocator);
        tensor_reports.deinit(allocator);
    }
    defer tensor_reports.deinit(allocator);

    var total_weights: u64 = 0;
    var total_quant_bytes: u64 = 0;
    var total_sumsq: f64 = 0.0;
    var total_sumerr: f64 = 0.0;
    var quantized_layers: usize = 0;
    var copied_tensors: usize = 0;
    var qad_ran_layers: usize = 0;
    var qad_total_sumsq: f64 = 0.0;
    var qad_total_before_sumerr: f64 = 0.0;
    var qad_total_after_sumerr: f64 = 0.0;
    var qad_unsupported_reason: ?[]const u8 = null;
    var source_bytes_read: u64 = 0;
    var source_metadata_bytes_read: u64 = 0;
    var skipped_bytes: u64 = 0;
    var skipped_tensors: u64 = 0;
    var skipped_shards: u64 = 0;

    if (drop_filter.active()) {
        var reader = try sf_shards.SourceReader.open(allocator, io, cfg.src, .{
            .filter = drop_filter.nameFilter(),
        });
        defer reader.deinit();
        var consumed = std.StringHashMap(void).init(allocator);
        defer consumed.deinit();
        const inc_ptr = optRegexPtr(&include_re);
        const p6_ptr = optRegexPtr(&plain6_re);
        const t6_ptr = optRegexPtr(&tier6_re);
        const p8_ptr = optRegexPtr(&plain8_re);
        const rt_ptr = optRegexPtr(&row_table_re);

        for (reader.fields) |*field| {
            const name = field.name;
            if (!std.mem.endsWith(u8, name, ".weight")) continue;
            if (!filteredV6NameEligible(name)) continue;
            if (sourceFieldIsPackedWeight(field)) {
                const logical_opt = try sourceFieldPackedLogicalShape(field);
                const logical = logical_opt orelse continue;
                var shape = [2]usize{ logical[0], logical[1] };
                if (!isEligibleV6(name, &shape, true, inc_ptr, &exclude_re, &hard_v6, cfg.rot_in, p6_ptr, t6_ptr, p8_ptr, rt_ptr)) {
                    continue;
                }
                var matches: usize = 0;
                const scale_opt = try findSourceScaleCompanion(&reader, name, &matches);
                if (matches == 0 or scale_opt == null) return error.MissingScalePair;
                if (matches > 1) return error.DuplicateScalePair;
                const scale = scale_opt.?;
                const weight_data = try reader.readField(allocator, field);
                defer allocator.free(weight_data);
                const scale_data = try reader.readField(allocator, scale);
                defer allocator.free(scale_data);
                const decoded = try decodeMxSourceFields(allocator, field, weight_data, scale, scale_data);
                defer allocator.free(decoded.data);
                if (decoded.rows != shape[0] or decoded.cols != shape[1] or
                    decoded.data.len != shape[0] * shape[1])
                {
                    return error.InvalidSourceMatrixShape;
                }
                const codec_t = try codecForName(cfg.bpw_map, name, codec);
                try used_codecs.put(codec_t.name, {});
                const stats = try quantEncodeMatrixData(
                    allocator,
                    oa,
                    &out_fields,
                    name,
                    decoded.rows,
                    decoded.cols,
                    decoded.data,
                    codec_t,
                    blk_k,
                    cfg.qad,
                );
                quantized_layers += 1;
                total_weights += stats.weights;
                total_quant_bytes += stats.bytes;
                total_sumsq += stats.sumsq;
                total_sumerr += stats.sumerr;
                if (cfg.qad) {
                    if (stats.qad_ran) {
                        qad_ran_layers += 1;
                        qad_total_sumsq += stats.sumsq;
                        qad_total_before_sumerr += stats.qad_before_sumerr;
                        qad_total_after_sumerr += stats.sumerr;
                    } else if (qad_unsupported_reason == null) {
                        qad_unsupported_reason = stats.qad_reason orelse "unsupported_tensor";
                    }
                }
                if (progress) |p| {
                    const msg = try std.fmt.allocPrint(
                        allocator,
                        "quantized {s} [{d},{d}] codec={s} (cid={d})",
                        .{ name, stats.rows, stats.cols, codec_t.name, codec_t.code_id },
                    );
                    defer allocator.free(msg);
                    p.log(allocator, msg);
                }
                try v6AppendTensorReport(allocator, &tensor_reports, cfg, codec_t, name, stats);
                try consumed.put(name, {});
                try consumed.put(scale.name, {});
            } else if (sourceFieldFloating(field)) {
                if (!isEligibleV6(name, field.shape, true, inc_ptr, &exclude_re, &hard_v6, cfg.rot_in, p6_ptr, t6_ptr, p8_ptr, rt_ptr)) {
                    continue;
                }
                const weight_data = try reader.readField(allocator, field);
                defer allocator.free(weight_data);
                const f32_data = try sourceFieldToF32(allocator, field, weight_data);
                defer allocator.free(f32_data);
                const codec_t = try codecForName(cfg.bpw_map, name, codec);
                try used_codecs.put(codec_t.name, {});
                const stats = try quantEncodeMatrixData(
                    allocator,
                    oa,
                    &out_fields,
                    name,
                    field.shape[0],
                    field.shape[1],
                    f32_data,
                    codec_t,
                    blk_k,
                    cfg.qad,
                );
                quantized_layers += 1;
                total_weights += stats.weights;
                total_quant_bytes += stats.bytes;
                total_sumsq += stats.sumsq;
                total_sumerr += stats.sumerr;
                if (cfg.qad) {
                    if (stats.qad_ran) {
                        qad_ran_layers += 1;
                        qad_total_sumsq += stats.sumsq;
                        qad_total_before_sumerr += stats.qad_before_sumerr;
                        qad_total_after_sumerr += stats.sumerr;
                    } else if (qad_unsupported_reason == null) {
                        qad_unsupported_reason = stats.qad_reason orelse "unsupported_tensor";
                    }
                }
                if (progress) |p| {
                    const msg = try std.fmt.allocPrint(
                        allocator,
                        "quantized {s} [{d},{d}] codec={s} (cid={d})",
                        .{ name, stats.rows, stats.cols, codec_t.name, codec_t.code_id },
                    );
                    defer allocator.free(msg);
                    p.log(allocator, msg);
                }
                try v6AppendTensorReport(allocator, &tensor_reports, cfg, codec_t, name, stats);
                try consumed.put(name, {});
            }
        }
        for (reader.fields) |*field| {
            if (consumed.contains(field.name)) continue;
            const dtype = try DType.fromName(field.dtype);
            const name_copy = try oa.dupe(u8, field.name);
            const shape_copy = try oa.dupe(usize, field.shape);
            const data = try reader.readField(oa, field);
            try v6AppendRawTensor(oa, &out_fields, name_copy, dtype, shape_copy, data);
            copied_tensors += 1;
        }
        source_bytes_read = reader.stats.payload_bytes_read;
        source_metadata_bytes_read = reader.stats.metadataBytesRead();
        skipped_bytes = reader.stats.skipped_bytes;
        skipped_tensors = reader.stats.skipped_tensors;
        skipped_shards = reader.stats.shards_skipped;
    } else if (packed_mode) {
        packed_opt = try PackedMatrices.open(allocator, io, cfg.src);
        const packed_mats = &packed_opt.?;
        var consumed = std.StringHashMap(void).init(allocator);
        defer consumed.deinit();
        const inc_ptr = optRegexPtr(&include_re);
        const p6_ptr = optRegexPtr(&plain6_re);
        const t6_ptr = optRegexPtr(&tier6_re);
        const p8_ptr = optRegexPtr(&plain8_re);
        const rt_ptr = optRegexPtr(&row_table_re);
        for (packed_mats.matrices) |matrix| {
            if (!matrix.roleAllowsQuantization()) continue;
            const shape = [2]usize{ matrix.rows, matrix.cols };
            const eligible = isEligibleV6(
                matrix.name,
                &shape,
                true,
                inc_ptr,
                &exclude_re,
                &hard_v6,
                cfg.rot_in,
                p6_ptr,
                t6_ptr,
                p8_ptr,
                rt_ptr,
            );
            if (!eligible) continue;
            var decoded = try packed_mats.decode(matrix, allocator);
            defer decoded.deinit();
            if (decoded.rows != matrix.rows or decoded.cols != matrix.cols or
                decoded.data.len != matrix.rows * matrix.cols)
            {
                return error.InvalidSourceMatrixShape;
            }
                const codec_t = try codecForName(cfg.bpw_map, matrix.name, codec);
                try used_codecs.put(codec_t.name, {});
                const stats = try quantEncodeMatrixData(
                    allocator,
                    oa,
                    &out_fields,
                    matrix.name,
                    matrix.rows,
                    matrix.cols,
                    decoded.data,
                    codec_t,
                    blk_k,
                    cfg.qad,
                );
            quantized_layers += 1;
            total_weights += stats.weights;
            total_quant_bytes += stats.bytes;
            total_sumsq += stats.sumsq;
            total_sumerr += stats.sumerr;
            if (cfg.qad) {
                if (stats.qad_ran) {
                    qad_ran_layers += 1;
                    qad_total_sumsq += stats.sumsq;
                    qad_total_before_sumerr += stats.qad_before_sumerr;
                    qad_total_after_sumerr += stats.sumerr;
                } else if (qad_unsupported_reason == null) {
                    qad_unsupported_reason = stats.qad_reason orelse "unsupported_tensor";
                }
            }
            if (progress) |p| {
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "quantized {s} [{d},{d}] codec={s} (cid={d})",
                    .{ matrix.name, stats.rows, stats.cols, codec_t.name, codec_t.code_id },
                );
                defer allocator.free(msg);
                p.log(allocator, msg);
            }
            var item = JsonObject.empty;
            errdefer {
                var tmp = JsonValue{ .object = item };
                tmp.deinit(allocator);
            }
            try jsonObjectPutString(allocator, &item, "name", matrix.name);
            try jsonObjectPut(allocator, &item, "rows", .{ .integer = @intCast(stats.rows) });
            try jsonObjectPut(allocator, &item, "cols", .{ .integer = @intCast(stats.cols) });
            try jsonObjectPut(allocator, &item, "codec_id", .{ .integer = @intCast(codec_t.code_id) });
            try jsonObjectPut(allocator, &item, "weights", .{ .integer = @intCast(stats.weights) });
            if (quantSqnrDb(stats.sumsq, stats.sumerr)) |q| {
                try jsonObjectPut(allocator, &item, "sqnr_db", .{ .float = q });
            } else {
                try jsonObjectPut(allocator, &item, "sqnr_db", .null);
            }
            if (cfg.qad) {
                try jsonObjectPut(allocator, &item, "qad", .{ .boolean = stats.qad_ran });
                if (stats.qad_ran) {
                    try jsonObjectPutString(allocator, &item, "qad_objective", stats.qad_objective orelse QUANT_QAD_OBJECTIVE);
                    if (stats.qad_sqnr_delta_db) |d| {
                        try jsonObjectPut(allocator, &item, "qad_sqnr_delta_db", .{ .float = d });
                    } else {
                        try jsonObjectPut(allocator, &item, "qad_sqnr_delta_db", .null);
                    }
                } else {
                    try jsonObjectPutString(allocator, &item, "qad_reason", stats.qad_reason orelse "unsupported_tensor");
                }
            }
            try tensor_reports.append(allocator, .{ .object = item });
            item = JsonObject.empty;
            try markPackedBindingConsumed(&consumed, matrix.binding);
        }
        for (names) |name| {
            if (consumed.contains(name)) continue;
            const shard = cp.weight_map.get(name) orelse continue;
            const sf = try cp.getHandle(shard);
            const meta = sf.entries.get(name) orelse return error.TensorNotFound;
            const header_len_u64 = std.mem.readInt(u64, sf.bytes[0..8], .little);
            const data_base = 8 + @as(usize, @intCast(header_len_u64));
            const start_file = data_base + meta.data_start;
            const end_file = data_base + meta.data_end;
            if (end_file > sf.bytes.len or start_file > end_file) return error.InvalidSafetensors;
            try v6AppendRawTensor(oa, &out_fields, name, meta.dtype, meta.shape, sf.bytes[start_file..end_file]);
            copied_tensors += 1;
        }
    } else {
        for (names) |name| {
        const shard = cp.weight_map.get(name) orelse continue;
        const sf = try cp.getHandle(shard);
        const meta = sf.entries.get(name) orelse return error.TensorNotFound;
        const floating = meta.dtype.isModelFloatEligible();
        const inc_ptr = optRegexPtr(&include_re);
        const p6_ptr = optRegexPtr(&plain6_re);
        const t6_ptr = optRegexPtr(&tier6_re);
        const p8_ptr = optRegexPtr(&plain8_re);
        const rt_ptr = optRegexPtr(&row_table_re);
        if (try isFusedExpertTensor(allocator, name, meta.shape, floating, inc_ptr, &exclude_re)) {
            return error.UnsupportedFusedExpertQuantize;
        }
        const eligible = isEligibleV6(
            name,
            meta.shape,
            floating,
            inc_ptr,
            &exclude_re,
            &hard_v6,
            cfg.rot_in,
            p6_ptr,
            t6_ptr,
            p8_ptr,
            rt_ptr,
        );
        if (!eligible) {
            const header_len_u64 = std.mem.readInt(u64, sf.bytes[0..8], .little);
            const data_base = 8 + @as(usize, @intCast(header_len_u64));
            const start_file = data_base + meta.data_start;
            const end_file = data_base + meta.data_end;
            if (end_file > sf.bytes.len or start_file > end_file) return error.InvalidSafetensors;
            try v6AppendRawTensor(oa, &out_fields, name, meta.dtype, meta.shape, sf.bytes[start_file..end_file]);
            copied_tensors += 1;
            continue;
        }
        const codec_t = try codecForName(cfg.bpw_map, name, codec);
        try used_codecs.put(codec_t.name, {});
        const stats = try quantEncodeTensor(allocator, oa, &out_fields, sf, name, codec_t, blk_k, cfg.qad);
        quantized_layers += 1;
        total_weights += stats.weights;
        total_quant_bytes += stats.bytes;
        total_sumsq += stats.sumsq;
        total_sumerr += stats.sumerr;
        if (cfg.qad) {
            if (stats.qad_ran) {
                qad_ran_layers += 1;
                qad_total_sumsq += stats.sumsq;
                qad_total_before_sumerr += stats.qad_before_sumerr;
                qad_total_after_sumerr += stats.sumerr;
            } else if (qad_unsupported_reason == null) {
                qad_unsupported_reason = stats.qad_reason orelse "unsupported_tensor";
            }
        }
        if (progress) |p| {
            const msg = try std.fmt.allocPrint(
                allocator,
                "quantized {s} [{d},{d}] codec={s} (cid={d})",
                .{ name, stats.rows, stats.cols, codec_t.name, codec_t.code_id },
            );
            defer allocator.free(msg);
            p.log(allocator, msg);
        }
        var item = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = item };
            tmp.deinit(allocator);
        }
        try jsonObjectPutString(allocator, &item, "name", name);
        try jsonObjectPut(allocator, &item, "rows", .{ .integer = @intCast(stats.rows) });
        try jsonObjectPut(allocator, &item, "cols", .{ .integer = @intCast(stats.cols) });
        try jsonObjectPut(allocator, &item, "codec_id", .{ .integer = @intCast(codec_t.code_id) });
        try jsonObjectPut(allocator, &item, "weights", .{ .integer = @intCast(stats.weights) });
        if (quantSqnrDb(stats.sumsq, stats.sumerr)) |q| {
            try jsonObjectPut(allocator, &item, "sqnr_db", .{ .float = q });
        } else {
            try jsonObjectPut(allocator, &item, "sqnr_db", .null);
        }
        if (cfg.qad) {
            try jsonObjectPut(allocator, &item, "qad", .{ .boolean = stats.qad_ran });
            if (stats.qad_ran) {
                try jsonObjectPutString(allocator, &item, "qad_objective", stats.qad_objective orelse QUANT_QAD_OBJECTIVE);
                if (stats.qad_sqnr_delta_db) |d| {
                    try jsonObjectPut(allocator, &item, "qad_sqnr_delta_db", .{ .float = d });
                } else {
                    try jsonObjectPut(allocator, &item, "qad_sqnr_delta_db", .null);
                }
            } else {
                try jsonObjectPutString(allocator, &item, "qad_reason", stats.qad_reason orelse "unsupported_tensor");
            }
        }
            try tensor_reports.append(allocator, .{ .object = item });
            item = JsonObject.empty;
        }
    }
    if (quantized_layers == 0) return error.NoEligibleWeights;
    const actual_bpw: f64 = if (total_weights > 0)
        @as(f64, @floatFromInt(total_quant_bytes)) * 8.0 / @as(f64, @floatFromInt(total_weights))
    else
        0.0;
    const qad_did_run = cfg.qad and qad_ran_layers > 0;

    const dst = cfg.dst;
    const shard_budget: usize = if (cfg.shard_bytes) |sb| sb else blk: {
        const mb = std.math.cast(usize, cfg.max_shard_mb) orelse return error.InvalidConfig;
        const bytes = std.math.mul(usize, mb, 1024 * 1024) catch return error.InvalidConfig;
        if (bytes == 0) return error.InvalidConfig;
        break :blk bytes;
    };
    var total_payload: u64 = 0;
    for (out_fields.items) |field| {
        total_payload = std.math.add(u64, total_payload, @intCast(field.data.len)) catch return error.TotalSizeOverflow;
    }
    const use_sharded = cfg.shard_bytes != null or
        cfg.max_shard_mb < 4096 or
        total_payload > @as(u64, shard_budget);
    if (use_sharded) {
        try std.Io.Dir.cwd().createDirPath(io, dst);
        var sw_fields = std.ArrayList(sw.Field).empty;
        defer sw_fields.deinit(allocator);
        for (out_fields.items) |field| {
            try sw_fields.append(allocator, .{
                .name = field.name,
                .dtype = field.dtype.name(),
                .shape = field.shape,
                .data = field.data,
            });
        }
        var plan = try sf_shards.writeShards(allocator, io, dst, sw_fields.items, shard_budget);
        plan.deinit();
    } else {
        const st_path = try pathJoin(allocator, dst, "model.safetensors");
        defer allocator.free(st_path);
        try quantWriteSafetensors(allocator, io, st_path, out_fields.items);
    }

    var out_cfg = try cloneJson(allocator, &cp.config);
    defer out_cfg.deinit(allocator);
    if (out_cfg != .object) return error.InvalidModelConfig;
    const effective_drop_pattern = try drop_filter.effectivePatternAlloc(allocator);
    defer if (effective_drop_pattern) |p| allocator.free(p);
    if (drop_filter.text_only) {
        var key_index: usize = 0;
        while (key_index < out_cfg.object.count()) {
            const key = out_cfg.object.keys()[key_index];
            if (nonTextConfigKey(key)) {
                if (out_cfg.object.fetchSwapRemove(key)) |removed| {
                    allocator.free(removed.key);
                    var removed_value = removed.value;
                    removed_value.deinit(allocator);
                }
            } else {
                key_index += 1;
            }
        }
        try jsonObjectPut(allocator, &out_cfg.object, "text_only", .{ .boolean = true });
    }
    var qcfg = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = qcfg };
        tmp.deinit(allocator);
    }
    try jsonObjectPutString(allocator, &qcfg, "quant_method", "hi2");
    try jsonObjectPutString(allocator, &qcfg, "format_version", "6.2");
    try jsonObjectPutString(allocator, &qcfg, "codebook", "u24_trellis");
    try jsonObjectPutString(allocator, &qcfg, "transform", "fwht_1d");
    try jsonObjectPutString(allocator, &qcfg, "activation_quant", "pertok_sym_int8");
    try jsonObjectPut(allocator, &qcfg, "outer_svh", .{ .boolean = true });
    try jsonObjectPut(allocator, &qcfg, "rot_in", .{ .integer = 128 });
    try jsonObjectPut(allocator, &qcfg, "rot_out", .{ .integer = 1 });
    try jsonObjectPut(allocator, &qcfg, "col_seed", .{ .integer = @as(i64, QUANT_COL_SEED) });
    try jsonObjectPut(allocator, &qcfg, "row_seed", .{ .integer = @as(i64, QUANT_ROW_SEED) });
    const tile_arr = try allocator.alloc(JsonValue, 2);
    tile_arr[0] = .{ .integer = 16 };
    tile_arr[1] = .{ .integer = 16 };
    try jsonObjectPut(allocator, &qcfg, "tile", .{ .array = tile_arr });
    const req_arr = try allocator.alloc(JsonValue, used_codecs.count());
    var req_it = used_codecs.keyIterator();
    var req_i: usize = 0;
    while (req_it.next()) |req_name| : (req_i += 1) {
        req_arr[req_i] = try jsonString(allocator, req_name.*);
    }
    try jsonObjectPut(allocator, &qcfg, "requires", .{ .array = req_arr });
    try jsonObjectPut(allocator, &qcfg, "target_bpw", .{ .float = cfg.target_bpw });
    try jsonObjectPutString(allocator, &qcfg, "rounding", "nearest");
    try jsonObjectPut(allocator, &qcfg, "qad", .{ .boolean = qad_did_run });
    if (blk_k > 0) try jsonObjectPut(allocator, &qcfg, "blk_k", .{ .integer = @intCast(blk_k) });
    if (drop_filter.active()) {
        try jsonObjectPut(allocator, &qcfg, "text_only", .{ .boolean = drop_filter.text_only });
        if (effective_drop_pattern) |pat| try jsonObjectPutString(allocator, &qcfg, "exclude_tensors", pat);
        try jsonObjectPut(allocator, &qcfg, "source_bytes_read", .{ .integer = @intCast(source_bytes_read) });
        try jsonObjectPut(allocator, &qcfg, "source_metadata_bytes_read", .{ .integer = @intCast(source_metadata_bytes_read) });
        try jsonObjectPut(allocator, &qcfg, "source_total_bytes_read", .{ .integer = @intCast(source_bytes_read + source_metadata_bytes_read) });
        try jsonObjectPut(allocator, &qcfg, "output_bytes_written", .{ .integer = @intCast(total_payload) });
        try jsonObjectPut(allocator, &qcfg, "skipped_bytes", .{ .integer = @intCast(skipped_bytes) });
        try jsonObjectPut(allocator, &qcfg, "skipped_tensors", .{ .integer = @intCast(skipped_tensors) });
        try jsonObjectPut(allocator, &qcfg, "skipped_shards", .{ .integer = @intCast(skipped_shards) });
    }
    try jsonObjectPut(allocator, &out_cfg.object, "quantization_config", .{ .object = qcfg });
    qcfg = JsonObject.empty;
    const cfg_path = try pathJoin(allocator, dst, "config.json");
    defer allocator.free(cfg_path);
    try atomicWriteJson(allocator, io, cfg_path, &out_cfg);

    var report = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = report };
        tmp.deinit(allocator);
    }
    try jsonObjectPut(allocator, &report, "schema_version", .{ .integer = SCHEMA_VERSION });
    try jsonObjectPutString(allocator, &report, "format_version", "6.2");
    try jsonObjectPutString(allocator, &report, "codebook", "u24_trellis");
    try jsonObjectPutString(allocator, &report, "codec", codec.name);
    try jsonObjectPut(allocator, &report, "codec_id", .{ .integer = @intCast(codec.code_id) });
    try jsonObjectPut(allocator, &report, "target_bpw", .{ .float = cfg.target_bpw });
    try jsonObjectPut(allocator, &report, "actual_quant_bpw", .{ .float = actual_bpw });
    try jsonObjectPut(allocator, &report, "quantized_layers", .{ .integer = @intCast(quantized_layers) });
    try jsonObjectPut(allocator, &report, "non_quant_tensors", .{ .integer = @intCast(copied_tensors) });
    try jsonObjectPut(allocator, &report, "weights", .{ .integer = @intCast(total_weights) });
    if (drop_filter.active()) {
        try jsonObjectPut(allocator, &report, "text_only", .{ .boolean = drop_filter.text_only });
        if (effective_drop_pattern) |pat| try jsonObjectPutString(allocator, &report, "exclude_tensors", pat);
        try jsonObjectPut(allocator, &report, "source_bytes_read", .{ .integer = @intCast(source_bytes_read) });
        try jsonObjectPut(allocator, &report, "source_metadata_bytes_read", .{ .integer = @intCast(source_metadata_bytes_read) });
        try jsonObjectPut(allocator, &report, "source_total_bytes_read", .{ .integer = @intCast(source_bytes_read + source_metadata_bytes_read) });
        try jsonObjectPut(allocator, &report, "output_bytes_written", .{ .integer = @intCast(total_payload) });
        try jsonObjectPut(allocator, &report, "skipped_bytes", .{ .integer = @intCast(skipped_bytes) });
        try jsonObjectPut(allocator, &report, "skipped_tensors", .{ .integer = @intCast(skipped_tensors) });
        try jsonObjectPut(allocator, &report, "skipped_shards", .{ .integer = @intCast(skipped_shards) });
    }
    if (quantSqnrDb(total_sumsq, total_sumerr)) |q| {
        try jsonObjectPut(allocator, &report, "sqnr_db", .{ .float = q });
    } else {
        try jsonObjectPut(allocator, &report, "sqnr_db", .null);
    }
    try jsonObjectPut(allocator, &report, "qad", .{ .boolean = qad_did_run });
    if (qad_did_run) {
        try jsonObjectPutString(allocator, &report, "qad_objective", QUANT_QAD_OBJECTIVE);
        if (quantSqnrDb(qad_total_sumsq, qad_total_before_sumerr)) |q| {
            try jsonObjectPut(allocator, &report, "qad_sqnr_before_db", .{ .float = q });
        } else {
            try jsonObjectPut(allocator, &report, "qad_sqnr_before_db", .null);
        }
        if (quantSqnrDb(qad_total_sumsq, qad_total_after_sumerr)) |q| {
            try jsonObjectPut(allocator, &report, "qad_sqnr_after_db", .{ .float = q });
        } else {
            try jsonObjectPut(allocator, &report, "qad_sqnr_after_db", .null);
        }
        if (quantSqnrDeltaDb(qad_total_sumsq, qad_total_before_sumerr, qad_total_after_sumerr)) |d| {
            try jsonObjectPut(allocator, &report, "qad_sqnr_delta_db", .{ .float = d });
        } else {
            try jsonObjectPut(allocator, &report, "qad_sqnr_delta_db", .null);
        }
    } else if (cfg.qad) {
        try jsonObjectPutString(allocator, &report, "qad_reason", qad_unsupported_reason orelse "unsupported_tensor");
    }
    const tensor_arr = try tensor_reports.toOwnedSlice(allocator);
    try jsonObjectPut(allocator, &report, "tensors", .{ .array = tensor_arr });
    const report_path = try pathJoin(allocator, dst, "hi2v6_report.json");
    defer allocator.free(report_path);
    var report_val = JsonValue{ .object = report };
    try atomicWriteJson(allocator, io, report_path, &report_val);
    if (progress) |p| {
        const msg = try std.fmt.allocPrint(
            allocator,
            "wrote {d} quantized tensors at {d:.3} actual bpw ({s})",
            .{ quantized_layers, actual_bpw, codec.name },
        );
        defer allocator.free(msg);
        p.log(allocator, msg);
    }
    return report_val;
}

pub fn quantizeRunBackend() RunBackend {
    return .{ .execute = quantizeRunBackendExecute };
}

pub fn executeRun(
    allocator: std.mem.Allocator,
    io: std.Io,
    rc: *const RunConfig,
    backend: RunBackend,
    progress: ?*Progress,
    options: ResolveOptions,
) !JsonValue {
    var resolved = try resolveConfig(allocator, io, rc, options);
    defer resolved.deinit();
    const cfg = &resolved.config;
    const mode_sel = resolveExecutionMode(cfg, &resolved.checkpoint_info, resolved.input_facts);
    var exec_mode = mode_sel.mode;
    if (cfg.trust_remote_code) exec_mode = "inmemory";
    const moe_layout = mode_sel.moe_layout;

    var local_identity: ?JsonValue = null;
    defer if (local_identity) |*id| id.deinit(allocator);
    const identity_ptr: *const JsonValue = if (resolved.identity) |*id|
        id
    else blk: {
        local_identity = try runIdentity(allocator, io, cfg);
        break :blk &local_identity.?;
    };
    const out_slice = [_][]const u8{cfg.dst};
    var session = try RunSession.init(allocator, io, cfg.workdir.?, identity_ptr, &out_slice);
    defer session.deinit();
    try session.enter();
    var completed = false;
    defer if (!completed) {
        session.fail("Error", "run failed", false) catch {};
    };

    var run_info = JsonObject.empty;
    defer {
        var tmp = JsonValue{ .object = run_info };
        tmp.deinit(allocator);
    }
    try jsonObjectPutString(allocator, &run_info, "workdir", cfg.workdir.?);
    try jsonObjectPutString(allocator, &run_info, "run_id", &session.run_id);
    try jsonObjectPutString(allocator, &run_info, "attempt_id", &session.attempt_id);
    const run_status = if (session.previous != null) "reused" else "running";
    try session.phase("run", run_status, &run_info);
    if (progress) |p| {
        var item = try p.event(allocator, "run", run_status, &run_info);
        item.deinit(allocator);
    }

    var facts_val = try resolved.input_facts.toJson(allocator);
    defer facts_val.deinit(allocator);
    try session.phase("preflight", "ok", jsonObjectPtr(&facts_val));
    logWrite(allocator, options.log, "preflight: {d} source tensors", .{resolved.input_facts.eligible_tensors});
    if (progress) |p| {
        const msg = try std.fmt.allocPrint(allocator, "preflight: {d} source tensors", .{resolved.input_facts.eligible_tensors});
        defer allocator.free(msg);
        p.log(allocator, msg);
    }

    const calib_file = try materializeCalib(allocator, io, cfg.calib, cfg.workdir.?);
    defer if (calib_file) |f| allocator.free(f);

    const bits_slice: []const u8 = cfg.bits orelse if (std.mem.eql(u8, cfg.format_version, "5.0")) defaultBitsV5(cfg.target_bpw) else &.{};
    if (std.mem.eql(u8, cfg.format_version, "5.0")) {
        var bits_buf = std.ArrayList(u8).empty;
        defer bits_buf.deinit(allocator);
        for (bits_slice) |b| {
            if (bits_buf.items.len > 0) try bits_buf.append(allocator, ',');
            const piece = try std.fmt.allocPrint(allocator, "{d}", .{b});
            defer allocator.free(piece);
            try bits_buf.appendSlice(allocator, piece);
        }
        const qmsg = try std.fmt.allocPrint(allocator, "quantize v{s} ({s}, dtype={s}, moe={s}): target_bpw={d} codebook={s}", .{
            cfg.format_version, exec_mode, cfg.model_dtype, moe_layout, cfg.target_bpw, cfg.codebook,
        });
        defer allocator.free(qmsg);
        logWrite(allocator, options.log, "{s}", .{qmsg});
        if (progress) |p| p.log(allocator, qmsg);
        const amsg = try std.fmt.allocPrint(allocator, "allocate: bits=[{s}] calibrated={s}", .{
            bits_buf.items, if (calib_file != null) "True" else "False",
        });
        defer allocator.free(amsg);
        logWrite(allocator, options.log, "{s}", .{amsg});
        if (progress) |p| p.log(allocator, amsg);
    } else {
        const qmsg = try std.fmt.allocPrint(allocator, "quantize v{s} ({s}, dtype={s}, moe={s}): target_bpw={d} codebook={s}", .{
            cfg.format_version, exec_mode, cfg.model_dtype, moe_layout, cfg.target_bpw, cfg.codebook,
        });
        defer allocator.free(qmsg);
        logWrite(allocator, options.log, "{s}", .{qmsg});
        if (progress) |p| p.log(allocator, qmsg);
    }

    var report = try backend.execute(backend.context, allocator, io, &resolved, calib_file, exec_mode, moe_layout, progress);
    errdefer report.deinit(allocator);
    if (report != .object) return error.InvalidBackendReport;
    const quantized_layers = report.getInteger("quantized_layers") orelse return error.InvalidBackendReport;
    const actual_bpw = report.getFloat("actual_quant_bpw") orelse return error.InvalidBackendReport;
    const emsg = try std.fmt.allocPrint(allocator, "encode: {d} layers, {d:.3} actual bpw", .{ quantized_layers, actual_bpw });
    defer allocator.free(emsg);
    logWrite(allocator, options.log, "{s}", .{emsg});
    if (progress) |p| p.log(allocator, emsg);
    var enc_details = JsonObject.empty;
    defer {
        var tmp = JsonValue{ .object = enc_details };
        tmp.deinit(allocator);
    }
    try jsonObjectPut(allocator, &enc_details, "quantized_layers", .{ .integer = quantized_layers });
    if (progress) |p| {
        var item = try p.event(allocator, "encode", "completed", &enc_details);
        item.deinit(allocator);
    }
    try session.phase("encode", "completed", null);
    const vmsg = try std.fmt.allocPrint(allocator, "validation: recording committed v{s} checkpoint", .{cfg.format_version});
    defer allocator.free(vmsg);
    logWrite(allocator, options.log, "{s}", .{vmsg});
    if (progress) |p| p.log(allocator, vmsg);
    try session.phase("validation", "running", null);
    var exp_details = JsonObject.empty;
    defer {
        var tmp = JsonValue{ .object = exp_details };
        tmp.deinit(allocator);
    }
    try jsonObjectPutString(allocator, &exp_details, "format_version", cfg.format_version);
    if (progress) |p| {
        var item = try p.event(allocator, "export", "completed", &exp_details);
        item.deinit(allocator);
    }
    try session.phase("export", "ok", &exp_details);
    try session.complete(&report);
    session.close();
    completed = true;
    return report;
}

// ---------------------------------------------------------------------------
// Workspace policy: operator roots, kind-scoped registrations, private state
// ---------------------------------------------------------------------------

const WS_PICKLE_SUFFIXES = [_][]const u8{ ".pt", ".pth", ".pkl", ".pickle", ".bin" };
const WS_KINDS = [_][]const u8{ "model", "calibration", "output", "artifact" };
const WS_FORBIDDEN = [_][]const u8{
    "token", "secret", "secrets", "password", "passwd", "credential", "credentials",
    "auth", "authorization", "apikey", "accesskey", "privatekey", "remotecode",
    "trustremotecode", "shell", "command", "commands", "function", "functions",
    "script", "code", "exec", "eval", "argv", "env", "environment",
};

pub fn workspaceErrorCode(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.InvalidPath => "invalid_path",
        error.UnconfiguredRoot => "unconfigured_root",
        error.PathEscape => "path_escape",
        error.InvalidKind => "invalid_kind",
        error.UnknownId => "unknown_id",
        error.IdKind => "id_kind",
        error.InvalidState => "invalid_state",
        error.StateBusy => "state_busy",
        error.InvalidRecipe => "invalid_recipe",
        error.ForbiddenField => "forbidden_field",
        error.InputOutputOverlap => "input_output_overlap",
        error.UntrustedCache => "untrusted_cache",
        else => null,
    };
}

fn wsAbsolute(value: []const u8) !void {
    if (value.len == 0 or hasNul(value)) return error.InvalidPath;
    if (!std.fs.path.isAbsolute(value)) return error.InvalidPath;
    if (hasPathTraversalComponent(value)) return error.InvalidPath;
}

fn wsCanonical(allocator: std.mem.Allocator, io: std.Io, path: []const u8, exists: bool) ![]u8 {
    return resolvePathAlloc(allocator, io, path, exists) catch error.InvalidPath;
}

fn wsLowerSuffix(name: []const u8, buf: *[32]u8) []const u8 {
    const suffix = pythonSuffix(name);
    if (suffix.len > buf.len) return suffix;
    for (suffix, 0..) |c, i| buf[i] = std.ascii.toLower(c);
    return buf[0..suffix.len];
}

fn wsPickleSuffix(name: []const u8) bool {
    var buf: [32]u8 = undefined;
    const lower = wsLowerSuffix(name, &buf);
    for (WS_PICKLE_SUFFIXES) |s| {
        if (std.mem.eql(u8, lower, s)) return true;
    }
    return false;
}

fn wsKindValid(kind: []const u8) bool {
    for (WS_KINDS) |k| {
        if (std.mem.eql(u8, kind, k)) return true;
    }
    return false;
}

fn wsBeneath(path: []const u8, roots: []const []u8) bool {
    for (roots) |root| {
        if (pathIsRelativeTo(path, root)) return true;
    }
    return false;
}

const WorkspaceRegistry = struct {
    value: JsonValue,

    fn deinit(self: *WorkspaceRegistry, allocator: std.mem.Allocator) void {
        self.value.deinit(allocator);
    }
};

fn registryDefault(allocator: std.mem.Allocator) !WorkspaceRegistry {
    var obj = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = obj };
        tmp.deinit(allocator);
    }
    try jsonObjectPut(allocator, &obj, "schema_version", .{ .integer = SCHEMA_VERSION });
    try jsonObjectPut(allocator, &obj, "registrations", .{ .object = JsonObject.empty });
    try jsonObjectPut(allocator, &obj, "managed", .{ .array = try allocator.alloc(JsonValue, 0) });
    return .{ .value = .{ .object = obj } };
}

fn validateRegistry(allocator: std.mem.Allocator, value: *const JsonValue) !void {
    _ = allocator;
    if (value.* != .object) return error.InvalidState;
    const obj = &value.object;
    if (obj.count() != 3) return error.InvalidState;
    const sv = obj.getPtr("schema_version") orelse return error.InvalidState;
    const sv_i = sv.asInteger() orelse return error.InvalidState;
    if (sv_i != SCHEMA_VERSION) return error.InvalidState;
    const regs = obj.getPtr("registrations") orelse return error.InvalidState;
    if (regs.* != .object) return error.InvalidState;
    const managed = obj.getPtr("managed") orelse return error.InvalidState;
    if (managed.* != .array) return error.InvalidState;
    for (managed.array) |item| {
        if (item != .string) return error.InvalidState;
    }
    var it = regs.object.iterator();
    while (it.next()) |entry| {
        const identifier = entry.key_ptr.*;
        if (entry.value_ptr.* != .object) return error.InvalidState;
        const item = &entry.value_ptr.object;
        if (item.count() != 2) return error.InvalidState;
        const kind_v = item.getPtr("kind") orelse return error.InvalidState;
        const path_v = item.getPtr("path") orelse return error.InvalidState;
        const kind = kind_v.asString() orelse return error.InvalidState;
        _ = path_v.asString() orelse return error.InvalidState;
        if (!wsKindValid(kind)) return error.InvalidState;
        if (!std.mem.startsWith(u8, identifier, kind)) return error.InvalidState;
        if (identifier.len <= kind.len or identifier[kind.len] != ':') return error.InvalidState;
    }
}

fn jsonArrayContainsString(arr: []const JsonValue, s: []const u8) bool {
    for (arr) |item| {
        const v = item.asString() orelse continue;
        if (std.mem.eql(u8, v, s)) return true;
    }
    return false;
}

pub const WorkspacePolicy = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    model_roots: [][]u8,
    calibration_roots: [][]u8,
    output_roots: [][]u8,
    state_root: []u8,

    fn initRoots(allocator: std.mem.Allocator, io: std.Io, values: []const []const u8) ![][ ]u8 {
        var result = std.ArrayList([]u8).empty;
        errdefer {
            for (result.items) |p| allocator.free(p);
            result.deinit(allocator);
        }
        for (values) |raw| {
            try wsAbsolute(raw);
            const canonical = try wsCanonical(allocator, io, raw, false);
            errdefer allocator.free(canonical);
            if (try statPath(allocator, io, canonical, true)) |st| {
                if (st.kind != .dir) return error.InvalidPath;
            }
            var duplicate = false;
            for (result.items) |existing| {
                if (std.mem.eql(u8, existing, canonical)) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) {
                allocator.free(canonical);
                continue;
            }
            try result.append(allocator, canonical);
        }
        return result.toOwnedSlice(allocator);
    }

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        model_roots: []const []const u8,
        calibration_roots: []const []const u8,
        output_roots: []const []const u8,
        state_root_raw: []const u8,
    ) !WorkspacePolicy {
        const mroots = try initRoots(allocator, io, model_roots);
        errdefer {
            for (mroots) |p| allocator.free(p);
            allocator.free(mroots);
        }
        const croots = try initRoots(allocator, io, calibration_roots);
        errdefer {
            for (croots) |p| allocator.free(p);
            allocator.free(croots);
        }
        const oroots = try initRoots(allocator, io, output_roots);
        errdefer {
            for (oroots) |p| allocator.free(p);
            allocator.free(oroots);
        }
        try wsAbsolute(state_root_raw);
        if (try statPath(allocator, io, state_root_raw, false)) |st| {
            if (st.kind == .symlink) return error.InvalidState;
        }
        const state_root = try wsCanonical(allocator, io, state_root_raw, false);
        errdefer allocator.free(state_root);
        const state_existed = pathExists(io, allocator, state_root) catch false;
        std.Io.Dir.cwd().createDirPath(io, state_root) catch return error.InvalidState;
        if (!state_existed) {
            const state_z = try dupeZ(allocator, state_root);
            defer allocator.free(state_z);
            if (std.c.chmod(state_z.ptr, 0o700) != 0) return error.InvalidState;
        }
        var policy = WorkspacePolicy{
            .allocator = allocator,
            .io = io,
            .model_roots = mroots,
            .calibration_roots = croots,
            .output_roots = oroots,
            .state_root = state_root,
        };
        try policy.checkState();
        return policy;
    }

    pub fn deinit(self: *WorkspacePolicy) void {
        for (self.model_roots) |p| self.allocator.free(p);
        self.allocator.free(self.model_roots);
        for (self.calibration_roots) |p| self.allocator.free(p);
        self.allocator.free(self.calibration_roots);
        for (self.output_roots) |p| self.allocator.free(p);
        self.allocator.free(self.output_roots);
        self.allocator.free(self.state_root);
        self.* = undefined;
    }

    fn checkState(self: *const WorkspacePolicy) !void {
        const st = statPath(self.allocator, self.io, self.state_root, false) catch return error.InvalidState;
        const info = st orelse return error.InvalidState;
        if (info.kind != .dir or info.uid != currentUid() or (info.mode & 0o777) != 0o700) return error.InvalidState;
        const canonical = resolvePathAlloc(self.allocator, self.io, self.state_root, true) catch return error.InvalidState;
        defer self.allocator.free(canonical);
        if (!std.mem.eql(u8, canonical, self.state_root)) return error.InvalidState;
    }

    fn stateEntry(self: *const WorkspacePolicy, path: []const u8) !void {
        const st = statPath(self.allocator, self.io, path, false) catch return error.InvalidState;
        const info = st orelse return;
        if (info.uid != currentUid() or (info.mode & 0o022) != 0) return error.InvalidState;
        if (info.kind != .file and info.kind != .dir) return error.InvalidState;
        if (info.kind == .file and info.nlink != 1) return error.InvalidState;
    }

    fn acquireRegistryLock(self: *const WorkspacePolicy) !LockGuard {
        try self.checkState();
        const lock_path = try pathJoin(self.allocator, self.state_root, ".workspace.lock");
        defer self.allocator.free(lock_path);
        try self.stateEntry(lock_path);
        return LockGuard.acquire(self.io, lock_path) catch |err| switch (err) {
            error.ResourceBusy => return error.StateBusy,
            else => return error.InvalidState,
        };
    }

    fn readRegistry(self: *const WorkspacePolicy, allocator: std.mem.Allocator) !WorkspaceRegistry {
        const path = try pathJoin(allocator, self.state_root, "workspace.json");
        defer allocator.free(path);
        self.stateEntry(path) catch return error.InvalidState;
        const st = statPath(allocator, self.io, path, false) catch return error.InvalidState;
        if (st == null) return try registryDefault(allocator);
        if (st.?.kind != .file) return error.InvalidState;
        const bytes = readFileAlloc(self.io, allocator, path, 64 * 1024 * 1024) catch return error.InvalidState;
        defer allocator.free(bytes);
        var value = parseJson(allocator, bytes) catch return error.InvalidState;
        errdefer value.deinit(allocator);
        try validateRegistry(allocator, &value);
        return .{ .value = value };
    }

    fn writeRegistry(self: *const WorkspacePolicy, registry: *const WorkspaceRegistry) !void {
        const path = try pathJoin(self.allocator, self.state_root, "workspace.json");
        defer self.allocator.free(path);
        atomicWriteJson(self.allocator, self.io, path, &registry.value) catch return error.InvalidState;
    }

    fn rootsForKind(self: *const WorkspacePolicy, kind: []const u8) []const []u8 {
        if (std.mem.eql(u8, kind, "model")) return self.model_roots;
        if (std.mem.eql(u8, kind, "calibration")) return self.calibration_roots;
        return self.output_roots;
    }

    fn checkLocation(
        self: *const WorkspacePolicy,
        path: []const u8,
        roots: []const []u8,
        kind: []const u8,
    ) !void {
        if (!wsBeneath(path, roots)) return error.PathEscape;
        if (pathsOverlap(path, self.state_root)) return error.UntrustedCache;
        if (std.mem.eql(u8, kind, "output") or std.mem.eql(u8, kind, "artifact")) {
            if (wsBeneath(path, self.model_roots) or wsBeneath(path, self.calibration_roots) or
                overlapsAny(path, self.model_roots) or overlapsAny(path, self.calibration_roots))
            {
                return error.InputOutputOverlap;
            }
        }
    }

    fn overlapsAny(path: []const u8, roots: []const []u8) bool {
        for (roots) |root| {
            if (pathsOverlap(path, root)) return true;
        }
        return false;
    }

    fn checkTree(
        self: *const WorkspacePolicy,
        allocator: std.mem.Allocator,
        root_path: []const u8,
        roots: []const []u8,
        kind: []const u8,
    ) !void {
        var pending = std.ArrayList([]u8).empty;
        defer {
            for (pending.items) |p| allocator.free(p);
            pending.deinit(allocator);
        }
        var visited = std.StringHashMapUnmanaged(void).empty;
        defer {
            var vit = visited.keyIterator();
            while (vit.next()) |k| allocator.free(k.*);
            visited.deinit(allocator);
        }
        const first = try allocator.dupe(u8, root_path);
        try pending.append(allocator, first);
        while (pending.pop()) |entry| {
            defer allocator.free(entry);
            const current = resolvePathAlloc(allocator, self.io, entry, true) catch return error.InvalidPath;
            defer allocator.free(current);
            if (std.mem.eql(u8, kind, "output") or std.mem.eql(u8, kind, "artifact")) {
                const entry_st = statPath(allocator, self.io, entry, false) catch return error.InvalidPath;
                if (entry_st != null and entry_st.?.kind == .symlink and
                    !std.mem.eql(u8, entry, root_path) and wsBeneath(current, self.model_roots))
                {
                    const base = std.fs.path.basename(entry);
                    var buf: [32]u8 = undefined;
                    const lower_suffix = wsLowerSuffix(base, &buf);
                    if (!std.mem.startsWith(u8, base, ".") and
                        !std.mem.startsWith(u8, base, "hi2_") and
                        !std.mem.startsWith(u8, base, "hi2v5_") and
                        !std.mem.startsWith(u8, base, "hi2v6_") and
                        !std.mem.eql(u8, base, "config.json") and
                        !std.mem.eql(u8, base, "model.safetensors.index.json") and
                        !std.mem.eql(u8, lower_suffix, ".safetensors") and
                        !isPickleLower(lower_suffix))
                    {
                        try self.checkTree(allocator, current, self.model_roots, "model");
                        continue;
                    }
                }
            }
            try self.checkLocation(current, roots, kind);
            const st_follow = statPath(allocator, self.io, current, true) catch return error.InvalidPath;
            const info = st_follow orelse return error.InvalidPath;
            if (info.kind == .dir) {
                if (visited.contains(current)) continue;
                const key = try allocator.dupe(u8, current);
                errdefer allocator.free(key);
                try visited.put(allocator, key, {});
                const names = listDirAlloc(allocator, self.io, current) catch return error.InvalidPath;
                defer freeNameList(allocator, names);
                for (names) |name| {
                    const child = try pathJoin(allocator, current, name);
                    errdefer allocator.free(child);
                    try pending.append(allocator, child);
                }
            } else if (info.kind != .file) {
                return error.InvalidPath;
            } else if (std.mem.eql(u8, kind, "output") and info.nlink != 1) {
                return error.InputOutputOverlap;
            } else if (!std.mem.eql(u8, kind, "output") and wsPickleSuffix(current)) {
                return error.UntrustedCache;
            }
        }
    }

    fn resolveKind(
        self: *const WorkspacePolicy,
        allocator: std.mem.Allocator,
        kind: []const u8,
        value: []const u8,
    ) ![]u8 {
        try self.checkState();
        var registry: ?WorkspaceRegistry = null;
        defer if (registry) |*r| r.deinit(allocator);
        var resolved_value: []const u8 = value;
        if (!std.mem.startsWith(u8, value, "/") and std.mem.indexOfScalar(u8, value, ':') != null) {
            const guard = try self.acquireRegistryLock();
            defer {
                var g = guard;
                g.release();
            }
            registry = try self.readRegistry(allocator);
            const regs = registry.?.value.getPtr("registrations") orelse return error.InvalidState;
            const item = regs.getPtr(value) orelse return error.UnknownId;
            const stored_kind = item.getString("kind") orelse return error.InvalidState;
            if (!std.mem.eql(u8, stored_kind, kind)) return error.IdKind;
            resolved_value = item.getString("path") orelse return error.InvalidState;
        }
        const roots = self.rootsForKind(kind);
        if (roots.len == 0) return error.UnconfiguredRoot;
        try wsAbsolute(resolved_value);
        const exists_required = !std.mem.eql(u8, kind, "output");
        const path = try wsCanonical(allocator, self.io, resolved_value, exists_required);
        errdefer allocator.free(path);
        try self.checkLocation(path, roots, kind);
        const st = statPath(allocator, self.io, path, true) catch return error.InvalidPath;
        const exists = st != null;
        if ((std.mem.eql(u8, kind, "model") or std.mem.eql(u8, kind, "output")) and exists and st.?.kind != .dir) {
            return error.InvalidPath;
        }
        if (std.mem.eql(u8, kind, "calibration") and (!exists or st.?.kind != .file)) {
            return error.InvalidPath;
        }
        if (std.mem.eql(u8, kind, "output")) {
            for (roots) |root| {
                if (std.mem.eql(u8, path, root)) return error.InputOutputOverlap;
            }
        }
        if (exists) try self.checkTree(allocator, path, roots, kind);
        return path;
    }

    pub fn resolveModel(self: *const WorkspacePolicy, allocator: std.mem.Allocator, value: []const u8) ![]u8 {
        return self.resolveKind(allocator, "model", value);
    }

    pub fn resolveCalibration(self: *const WorkspacePolicy, allocator: std.mem.Allocator, value: []const u8) ![]u8 {
        return self.resolveKind(allocator, "calibration", value);
    }

    pub fn resolveOutput(self: *const WorkspacePolicy, allocator: std.mem.Allocator, value: []const u8) ![]u8 {
        return self.resolveKind(allocator, "output", value);
    }

    pub fn resolveArtifact(self: *const WorkspacePolicy, allocator: std.mem.Allocator, value: []const u8) ![]u8 {
        return self.resolveKind(allocator, "artifact", value);
    }

    pub fn register(self: *const WorkspacePolicy, allocator: std.mem.Allocator, kind: []const u8, path: []const u8) ![]u8 {
        if (!wsKindValid(kind)) return error.InvalidKind;
        const canonical = try self.resolveKind(allocator, kind, path);
        defer allocator.free(canonical);
        const guard = try self.acquireRegistryLock();
        defer {
            var g = guard;
            g.release();
        }
        var registry = try self.readRegistry(allocator);
        defer registry.deinit(allocator);
        const regs = registry.value.getPtr("registrations") orelse return error.InvalidState;
        var it = regs.object.iterator();
        while (it.next()) |entry| {
            const item = entry.value_ptr;
            if (item.* != .object) return error.InvalidState;
            const existing_kind = item.getString("kind") orelse continue;
            const existing_path = item.getString("path") orelse continue;
            if (std.mem.eql(u8, existing_kind, kind) and std.mem.eql(u8, existing_path, canonical)) {
                return try allocator.dupe(u8, entry.key_ptr.*);
            }
        }
        const random = try randomHex(allocator, self.io, 16);
        defer allocator.free(random);
        const identifier = try std.fmt.allocPrint(allocator, "{s}:{s}", .{ kind, random });
        errdefer allocator.free(identifier);
        var item = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = item };
            tmp.deinit(allocator);
        }
        try jsonObjectPutString(allocator, &item, "kind", kind);
        try jsonObjectPutString(allocator, &item, "path", canonical);
        try jsonObjectPut(allocator, &regs.object, identifier, .{ .object = item });
        try self.writeRegistry(&registry);
        return identifier;
    }

    fn walkState(self: *const WorkspacePolicy, allocator: std.mem.Allocator, dir: []const u8) !void {
        const names = listDirAlloc(allocator, self.io, dir) catch return error.InvalidState;
        defer freeNameList(allocator, names);
        for (names) |name| {
            const child = try pathJoin(allocator, dir, name);
            defer allocator.free(child);
            try self.stateEntry(child);
            const st = statPath(allocator, self.io, child, false) catch return error.InvalidState;
            if (st) |info| {
                if (info.kind == .dir) try self.walkState(allocator, child);
            }
        }
    }

    fn managed(self: *const WorkspacePolicy, paths: []const []const u8) !void {
        const guard = try self.acquireRegistryLock();
        defer {
            var g = guard;
            g.release();
        }
        var registry = try self.readRegistry(self.allocator);
        defer registry.deinit(self.allocator);
        const managed_ptr = registry.value.getPtr("managed") orelse return error.InvalidState;
        for (paths) |path| {
            if (!wsBeneath(path, &[_][]u8{@constCast(self.state_root)})) {
                // path must be the state root itself or beneath it
                if (!std.mem.eql(u8, path, self.state_root)) return error.UntrustedCache;
            }
            try self.stateEntry(self.state_root);
            if (path.len > self.state_root.len and std.mem.startsWith(u8, path, self.state_root)) {
                const rel = path[self.state_root.len + 1 ..];
                var it = std.mem.splitScalar(u8, rel, '/');
                var prefix = std.ArrayList(u8).empty;
                defer prefix.deinit(self.allocator);
                try prefix.appendSlice(self.allocator, self.state_root);
                var components = std.ArrayList([]const u8).empty;
                defer components.deinit(self.allocator);
                while (it.next()) |comp| try components.append(self.allocator, comp);
                for (components.items[0 .. components.items.len]) |comp| {
                    if (prefix.items.len > 0 and prefix.items[prefix.items.len - 1] != '/') {
                        try prefix.append(self.allocator, '/');
                    }
                    try prefix.appendSlice(self.allocator, comp);
                    if (!std.mem.eql(u8, prefix.items, path)) {
                        try self.stateEntry(prefix.items);
                    }
                }
            }
            try self.stateEntry(path);
            const st = statPath(self.allocator, self.io, path, false) catch return error.InvalidState;
            if (st) |info| {
                if (info.kind != .dir) return error.UntrustedCache;
                if (!jsonArrayContainsString(managed_ptr.array, path)) {
                    const empty = dirIsEmpty(self.allocator, self.io, path) catch return error.InvalidState;
                    if (!empty) return error.UntrustedCache;
                }
                try self.walkState(self.allocator, path);
            }
        }
        var changed = false;
        const managed_paths = try self.allocator.alloc([]u8, paths.len);
        defer self.allocator.free(managed_paths);
        for (paths, 0..) |path, i| managed_paths[i] = try wsMakePrivateDir(self.allocator, self.io, path);
        defer for (managed_paths) |p| self.allocator.free(p);
        for (managed_paths) |path| {
            const mptr = registry.value.getPtr("managed") orelse return error.InvalidState;
            if (!jsonArrayContainsString(mptr.array, path)) {
                const old = mptr.array;
                const new_arr = try self.allocator.alloc(JsonValue, old.len + 1);
                @memcpy(new_arr[0..old.len], old);
                new_arr[old.len] = try jsonString(self.allocator, path);
                self.allocator.free(old);
                mptr.* = .{ .array = new_arr };
                changed = true;
            }
        }
        if (changed) try self.writeRegistry(&registry);
    }

    pub fn validateRecipe(
        self: *const WorkspacePolicy,
        allocator: std.mem.Allocator,
        document: *const JsonValue,
    ) !JsonValue {
        try jsonRecipeCheck(allocator, document);
        if (document.* != .object) return error.InvalidRecipe;
        const doc = &document.object;
        if (doc.count() != 2 or doc.getPtr("schema_version") == null or doc.getPtr("config") == null) return error.InvalidRecipe;
        const sv = doc.getPtr("schema_version").?;
        const sv_i = sv.asInteger() orelse return error.InvalidRecipe;
        if (sv_i != SCHEMA_VERSION) return error.InvalidRecipe;
        const cfg_val = doc.getPtr("config").?;
        if (cfg_val.* != .object) return error.InvalidRecipe;
        const cfg_obj = &cfg_val.object;
        if (cfg_obj.getPtr("src") == null or cfg_obj.getPtr("dst") == null) return error.InvalidRecipe;

        const Supplied = struct {
            value: ?JsonValue = null,
            init: bool = false,
        };
        var supplied_work = Supplied{};
        var supplied_cache = Supplied{};
        defer {
            if (supplied_work.value) |*v| v.deinit(allocator);
            if (supplied_cache.value) |*v| v.deinit(allocator);
        }
        if (cfg_obj.getPtr("workdir")) |w| {
            if (w.* != .null) {
                supplied_work.value = try cloneJson(allocator, w);
                supplied_work.init = true;
            }
        }
        if (cfg_obj.getPtr("cache_dir")) |c| {
            if (c.* != .null) {
                supplied_cache.value = try cloneJson(allocator, c);
                supplied_cache.init = true;
            }
        }

        var values = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = values };
            tmp.deinit(allocator);
        }
        var vit = cfg_obj.iterator();
        while (vit.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.eql(u8, key, "workdir") or std.mem.eql(u8, key, "cache_dir")) continue;
            var child = try cloneJson(allocator, entry.value_ptr);
            errdefer child.deinit(allocator);
            try jsonObjectPut(allocator, &values, key, child);
        }

        {
            const src_val = values.getPtr("src").?;
            const src_str = src_val.asString() orelse return error.InvalidPath;
            const resolved_src = try self.resolveModel(allocator, src_str);
            defer allocator.free(resolved_src);
            try jsonObjectPut(allocator, &values, "src", try jsonString(allocator, resolved_src));
        }
        {
            const dst_val = values.getPtr("dst").?;
            const dst_str = dst_val.asString() orelse return error.InvalidPath;
            const resolved_dst = try self.resolveOutput(allocator, dst_str);
            defer allocator.free(resolved_dst);
            try jsonObjectPut(allocator, &values, "dst", try jsonString(allocator, resolved_dst));
        }
        if (values.getPtr("calib")) |calib_val| {
            if (calib_val.* != .null) {
                var resolved_list = std.ArrayList(JsonValue).empty;
                defer {
                    for (resolved_list.items) |*v| v.deinit(allocator);
                    resolved_list.deinit(allocator);
                }
                const make_item = struct {
                    fn run(policy: *const WorkspacePolicy, a: std.mem.Allocator, v: *const JsonValue) !JsonValue {
                        const s = v.asString() orelse return error.InvalidPath;
                        const r = try policy.resolveCalibration(a, s);
                        defer a.free(r);
                        return try jsonString(a, r);
                    }
                };
                if (calib_val.* == .array) {
                    if (calib_val.array.len == 0) return error.InvalidRecipe;
                    for (calib_val.array) |item| {
                        const resolved_item = try make_item.run(self, allocator, &item);
                        errdefer {
                            var tmp = resolved_item;
                            tmp.deinit(allocator);
                        }
                        try resolved_list.append(allocator, resolved_item);
                    }
                } else if (calib_val.* == .string) {
                    const resolved_item = try make_item.run(self, allocator, calib_val);
                    try resolved_list.append(allocator, resolved_item);
                } else {
                    return error.InvalidPath;
                }
                try jsonObjectPut(allocator, &values, "calib", .{ .array = try resolved_list.toOwnedSlice(allocator) });
            }
        }
        if (values.getPtr("eval_path")) |eval_val| {
            if (eval_val.* != .null) {
                const s = eval_val.asString() orelse return error.InvalidPath;
                const resolved_eval = try self.resolveCalibration(allocator, s);
                defer allocator.free(resolved_eval);
                try jsonObjectPut(allocator, &values, "eval_path", try jsonString(allocator, resolved_eval));
            }
        }
        try jsonObjectPutString(allocator, &values, "workdir", self.state_root);

        var wrap = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = wrap };
            tmp.deinit(allocator);
        }
        try jsonObjectPut(allocator, &wrap, "schema_version", .{ .integer = SCHEMA_VERSION });
        try jsonObjectPut(allocator, &wrap, "config", .{ .object = values });
        values = JsonObject.empty;
        var wrap_val = JsonValue{ .object = wrap };
        // wrap is owned by defer cleanup
        var rc = configFromDict(allocator, &wrap_val, null) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return error.InvalidRecipe,
        };
        defer rc.deinit();
        var config = try configDict(&rc, allocator);
        errdefer config.deinit(allocator);

        var identity = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = identity };
            tmp.deinit(allocator);
        }
        var cit = config.object.iterator();
        while (cit.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.eql(u8, key, "workdir") or std.mem.eql(u8, key, "cache_dir")) continue;
            var child = try cloneJson(allocator, entry.value_ptr);
            errdefer child.deinit(allocator);
            try jsonObjectPut(allocator, &identity, key, child);
        }
        var identity_val = JsonValue{ .object = identity };
        const digest = try objectDigestHex(allocator, &identity_val);
        switch (identity_val) {
            .object => {},
            else => {},
        }
        const work_path = try std.fmt.allocPrint(allocator, "{s}/work/{s}", .{ self.state_root, &digest });
        defer allocator.free(work_path);
        const cache_path = try pathJoin(allocator, self.state_root, "cache");
        defer allocator.free(cache_path);

        if (supplied_work.init) {
            const v = supplied_work.value orelse return error.UntrustedCache;
            const s = v.asString() orelse return error.UntrustedCache;
            if (!std.mem.eql(u8, s, work_path)) return error.UntrustedCache;
        }
        if (supplied_cache.init) {
            const v = supplied_cache.value orelse return error.UntrustedCache;
            const s = v.asString() orelse return error.UntrustedCache;
            if (!std.mem.eql(u8, s, cache_path)) return error.UntrustedCache;
        }
        try jsonObjectPutString(allocator, &config.object, "workdir", work_path);
        try jsonObjectPutString(allocator, &config.object, "cache_dir", cache_path);
        const managed_paths = [_][]const u8{ work_path, cache_path };
        try self.managed(&managed_paths);

        var result = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = result };
            tmp.deinit(allocator);
        }
        try jsonObjectPut(allocator, &result, "schema_version", .{ .integer = SCHEMA_VERSION });
        try jsonObjectPut(allocator, &result, "config", config);
        config = .null;
        return .{ .object = result };
    }
};

fn isPickleLower(suffix: []const u8) bool {
    for (WS_PICKLE_SUFFIXES) |s| {
        if (std.mem.eql(u8, suffix, s)) return true;
    }
    return false;
}

fn wsMakePrivateDir(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) {
            std.Io.Dir.cwd().createDirPath(io, parent) catch return error.InvalidState;
            const parent_z = try dupeZ(allocator, parent);
            defer allocator.free(parent_z);
            _ = std.c.chmod(parent_z.ptr, 0o700);
        }
    }
    std.Io.Dir.cwd().createDirPath(io, path) catch return error.InvalidState;
    const path_z = try dupeZ(allocator, path);
    defer allocator.free(path_z);
    if (std.c.chmod(path_z.ptr, 0o700) != 0) return error.InvalidState;
    return try allocator.dupe(u8, path);
}

fn jsonKeyForbidden(allocator: std.mem.Allocator, key: []const u8) !bool {
    var compact = std.ArrayList(u8).empty;
    defer compact.deinit(allocator);
    for (key) |raw| {
        const c = std.ascii.toLower(raw);
        if (c != '_' and c != '-') try compact.append(allocator, c);
    }
    for (WS_FORBIDDEN) |word| {
        if (std.mem.eql(u8, compact.items, word)) return true;
    }
    var it = std.mem.splitAny(u8, key, "_-");
    while (it.next()) |token_raw| {
        if (token_raw.len == 0) continue;
        var lower_buf: [64]u8 = undefined;
        const token = if (token_raw.len <= lower_buf.len) blk: {
            for (token_raw, 0..) |raw, i| lower_buf[i] = std.ascii.toLower(raw);
            break :blk lower_buf[0..token_raw.len];
        } else token_raw;
        if (std.mem.eql(u8, token, "eval")) continue;
        for (WS_FORBIDDEN) |word| {
            if (std.mem.eql(u8, token, word)) return true;
        }
    }
    return false;
}

fn jsonRecipeCheck(allocator: std.mem.Allocator, value: *const JsonValue) !void {
    try jsonRecipeCheckDepth(allocator, value, 0);
}

fn jsonRecipeCheckDepth(allocator: std.mem.Allocator, value: *const JsonValue, depth: usize) !void {
    if (depth > 256) return error.InvalidRecipe;
    switch (value.*) {
        .object => |*obj| {
            var it = obj.iterator();
            while (it.next()) |entry| {
                if (try jsonKeyForbidden(allocator, entry.key_ptr.*)) return error.ForbiddenField;
                try jsonRecipeCheckDepth(allocator, entry.value_ptr, depth + 1);
            }
        },
        .array => |arr| {
            for (arr) |*child| try jsonRecipeCheckDepth(allocator, child, depth + 1);
        },
        .float => |f| {
            if (!std.math.isFinite(f)) return error.InvalidRecipe;
        },
        .string, .integer, .boolean, .null => {},
    }
}

// ---------------------------------------------------------------------------
// Durable single-host job registry and ownership leases
// ---------------------------------------------------------------------------

const JOB_ID_PREFIX = "job_";
const JOB_VISIBILITY_NAMES = [_][:0]const u8{ "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES" };

pub fn validateJobId(job_id: []const u8) !void {
    if (job_id.len != 36 or !std.mem.startsWith(u8, job_id, JOB_ID_PREFIX)) return error.InvalidJobId;
    for (job_id[JOB_ID_PREFIX.len..]) |c| {
        const ok = (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f');
        if (!ok) return error.InvalidJobId;
    }
}

fn jobPathValue(allocator: std.mem.Allocator, io: std.Io, raw: []const u8) ![]u8 {
    if (raw.len == 0) return error.InvalidJobPath;
    var expanded: []u8 = undefined;
    if (std.mem.eql(u8, raw, "~") or std.mem.startsWith(u8, raw, "~/")) {
        const home = envGet("HOME") orelse return error.InvalidJobPath;
        if (std.mem.eql(u8, raw, "~")) {
            expanded = try allocator.dupe(u8, home);
        } else {
            expanded = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ home, raw[2..] });
        }
    } else {
        expanded = try allocator.dupe(u8, raw);
    }
    defer allocator.free(expanded);
    return resolvePathAlloc(allocator, io, expanded, false) catch return error.InvalidJobPath;
}

fn jobJsonDataCheck(value: *const JsonValue) !void {
    switch (value.*) {
        .object => |*obj| {
            var it = obj.iterator();
            while (it.next()) |entry| try jobJsonDataCheck(entry.value_ptr);
        },
        .array => |arr| {
            for (arr) |*child| try jobJsonDataCheck(child);
        },
        .float => |f| if (!std.math.isFinite(f)) return error.InvalidJobRequest,
        else => {},
    }
}

fn jobNormalizePathField(allocator: std.mem.Allocator, io: std.Io, obj: *JsonObject, key: []const u8) !void {
    const v = obj.getPtr(key) orelse return;
    if (v.* == .null) return;
    const s = v.asString() orelse return error.InvalidJobPath;
    const resolved = try jobPathValue(allocator, io, s);
    defer allocator.free(resolved);
    try jsonObjectPut(allocator, obj, key, try jsonString(allocator, resolved));
}

fn jobNormalizePathList(
    allocator: std.mem.Allocator,
    io: std.Io,
    obj: *JsonObject,
    key: []const u8,
    split_commas: bool,
) !void {
    const v = obj.getPtr(key) orelse return;
    if (v.* == .null) return;
    if (split_commas and v.* == .string) {
        var pieces = std.ArrayList(JsonValue).empty;
        defer pieces.deinit(allocator);
        var it = std.mem.splitScalar(u8, v.string, ',');
        while (it.next()) |piece| {
            if (piece.len == 0) continue;
            const resolved = try jobPathValue(allocator, io, piece);
            defer allocator.free(resolved);
            try pieces.append(allocator, try jsonString(allocator, resolved));
        }
        try jsonObjectPut(allocator, obj, key, .{ .array = try pieces.toOwnedSlice(allocator) });
    } else if (v.* == .array) {
        var out = try allocator.alloc(JsonValue, v.array.len);
        var filled: usize = 0;
        errdefer {
            for (out[0..filled]) |*item| item.deinit(allocator);
            allocator.free(out);
        }
        for (v.array) |item| {
            const s = item.asString() orelse return error.InvalidJobPath;
            const resolved = try jobPathValue(allocator, io, s);
            defer allocator.free(resolved);
            out[filled] = try jsonString(allocator, resolved);
            filled += 1;
        }
        try jsonObjectPut(allocator, obj, key, .{ .array = out });
    }
}

fn jobVisibilityObject(allocator: std.mem.Allocator) !JsonValue {
    var obj = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = obj };
        tmp.deinit(allocator);
    }
    for (JOB_VISIBILITY_NAMES) |name| {
        if (envGet(name)) |value| {
            try jsonObjectPutString(allocator, &obj, name, value);
        }
    }
    return .{ .object = obj };
}

fn submissionDigest(
    allocator: std.mem.Allocator,
    io: std.Io,
    operation: []const u8,
    request: *const JsonValue,
    visibility: *const JsonValue,
) ![64]u8 {
    try jobJsonDataCheck(request);
    if (request.* != .object) return error.InvalidJobRequest;
    var submitted = try cloneJson(allocator, request);
    defer submitted.deinit(allocator);
    if (std.mem.eql(u8, operation, "quantize")) {
        if (submitted.getPtr("config")) |cfg| {
            if (cfg.* == .object) {
                const cfg_obj = &cfg.object;
                for ([_][]const u8{ "src", "dst", "workdir", "cache_dir", "path", "out", "text", "assets_from" }) |name| {
                    try jobNormalizePathField(allocator, io, cfg_obj, name);
                }
                try jobNormalizePathList(allocator, io, cfg_obj, "calib", true);
                try jobNormalizePathList(allocator, io, cfg_obj, "excluded", false);
            }
        }
    } else {
        for ([_][]const u8{ "src", "dst", "workdir", "cache_dir", "path", "out", "text", "assets_from" }) |name| {
            try jobNormalizePathField(allocator, io, &submitted.object, name);
        }
        try jobNormalizePathList(allocator, io, &submitted.object, "calib", true);
        try jobNormalizePathList(allocator, io, &submitted.object, "excluded", false);
    }
    var digest_obj = JsonObject.empty;
    defer {
        var tmp = JsonValue{ .object = digest_obj };
        tmp.deinit(allocator);
    }
    try jsonObjectPutString(allocator, &digest_obj, "operation", operation);
    try jsonObjectPut(allocator, &digest_obj, "request", try cloneJson(allocator, &submitted));
    try jsonObjectPut(allocator, &digest_obj, "visibility", try cloneJson(allocator, visibility));
    var val = JsonValue{ .object = digest_obj };
    return try objectDigestHex(allocator, &val);
}

pub const DeviceUuidProbe = *const fn (?*anyopaque, u64) ?[]const u8;

fn addUniqueResource(allocator: std.mem.Allocator, list: *std.ArrayList([]u8), value: []const u8) !void {
    for (list.items) |existing| {
        if (std.mem.eql(u8, existing, value)) return;
    }
    try list.append(allocator, try allocator.dupe(u8, value));
}

fn addJobDevices(
    allocator: std.mem.Allocator,
    values: []const []const u8,
    list: *std.ArrayList([]u8),
    probe_ctx: ?*anyopaque,
    probe: ?DeviceUuidProbe,
) !void {
    var added = false;
    for (values) |value| {
        if (std.mem.eql(u8, value, "cpu") or std.mem.startsWith(u8, value, "cpu:")) {
            if (std.mem.startsWith(u8, value, "cpu:")) {
                if (value.len == 4) return error.UnsupportedJobDevice;
                _ = std.fmt.parseInt(u64, value[4..], 10) catch return error.UnsupportedJobDevice;
            }
            try addUniqueResource(allocator, list, "device:cpu");
            added = true;
            continue;
        }
        if (std.mem.eql(u8, value, "cuda") or std.mem.startsWith(u8, value, "cuda:")) {
            var index: u64 = 0;
            if (std.mem.startsWith(u8, value, "cuda:")) {
                if (value.len == 5) return error.UnsupportedJobDevice;
                index = std.fmt.parseInt(u64, value[5..], 10) catch return error.UnsupportedJobDevice;
            }
            const uuid = if (probe) |p| (p(probe_ctx, index) orelse return error.CannotEstablishDeviceOwnership) else return error.CannotEstablishDeviceOwnership;
            if (uuid.len == 0) return error.CannotEstablishDeviceOwnership;
            const res = try std.fmt.allocPrint(allocator, "device:cuda:{s}", .{uuid});
            defer allocator.free(res);
            try addUniqueResource(allocator, list, res);
            added = true;
            continue;
        }
        return error.UnsupportedJobDevice;
    }
    if (!added) return error.UnsupportedJobDevice;
}

pub const PreparedJob = struct {
    request: JsonValue,
    resources: [][]u8,

    pub fn deinit(self: *PreparedJob, allocator: std.mem.Allocator) void {
        self.request.deinit(allocator);
        for (self.resources) |r| allocator.free(r);
        allocator.free(self.resources);
    }
};

fn sortResources(allocator: std.mem.Allocator, list: *std.ArrayList([]u8)) ![][]u8 {
    const owned = try list.toOwnedSlice(allocator);
    std.mem.sort([]u8, owned, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    return owned;
}

fn prepareJob(
    allocator: std.mem.Allocator,
    io: std.Io,
    operation: []const u8,
    request_in: *const JsonValue,
) !PreparedJob {
    _ = std.mem.eql(u8, operation, "quantize") or
        std.mem.eql(u8, operation, "validate") or
        std.mem.eql(u8, operation, "quality") or
        std.mem.eql(u8, operation, "portable") or return error.UnsupportedOperation;
    try jobJsonDataCheck(request_in);
    if (request_in.* != .object) return error.InvalidJobRequest;
    var request = try cloneJson(allocator, request_in);
    errdefer request.deinit(allocator);
    var resources = std.ArrayList([]u8).empty;
    errdefer {
        for (resources.items) |r| allocator.free(r);
        resources.deinit(allocator);
    }

    if (std.mem.eql(u8, operation, "quantize")) {
        var rc = configFromDict(allocator, &request, null) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return err,
        };
        defer rc.deinit();
        var resolved = resolveConfig(allocator, io, &rc, .{}) catch |err| return err;
        defer resolved.deinit();
        var norm = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = norm };
            tmp.deinit(allocator);
        }
        try jsonObjectPut(allocator, &norm, "schema_version", .{ .integer = SCHEMA_VERSION });
        try jsonObjectPut(allocator, &norm, "config", try configDict(&resolved.config, allocator));
        request.deinit(allocator);
        request = .{ .object = norm };
        norm = JsonObject.empty;
        try addJobDevices(allocator, resolved.config.devices, &resources, null, null);
        const p_work = try std.fmt.allocPrint(allocator, "path:{s}", .{resolved.config.workdir.?});
        defer allocator.free(p_work);
        try addUniqueResource(allocator, &resources, p_work);
        const p_dst = try std.fmt.allocPrint(allocator, "path:{s}", .{resolved.config.dst});
        defer allocator.free(p_dst);
        try addUniqueResource(allocator, &resources, p_dst);
    } else {
        const FieldSpec = struct { req: []const []const u8, opt: []const []const u8 };
        const spec: FieldSpec = if (std.mem.eql(u8, operation, "validate")) .{
            .req = &[_][]const u8{"path"},
            .opt = &[_][]const u8{},
        } else if (std.mem.eql(u8, operation, "portable")) .{
            .req = &[_][]const u8{ "src", "out" },
            .opt = &[_][]const u8{"assets_from"},
        } else .{
            .req = &[_][]const u8{ "src", "dst", "text" },
            .opt = &[_][]const u8{ "max_kld", "max_ppl_ratio", "excluded", "samples", "seq_len", "device", "dtype" },
        };
        const obj = &request.object;
        var kit = obj.iterator();
        while (kit.next()) |entry| {
            const key = entry.key_ptr.*;
            var allowed = false;
            for (spec.req) |r| if (std.mem.eql(u8, key, r)) {
                allowed = true;
            };
            for (spec.opt) |o| if (std.mem.eql(u8, key, o)) {
                allowed = true;
            };
            if (!allowed) return error.InvalidJobRequest;
        }
        for (spec.req) |name| {
            if (obj.getPtr(name) == null) return error.InvalidJobRequest;
        }
        for ([_][]const u8{ "path", "src", "out", "dst", "text", "assets_from" }) |name| {
            try jobNormalizePathField(allocator, io, obj, name);
        }
        for (spec.req) |name| {
            const v = obj.getPtr(name) orelse return error.InvalidJobRequest;
            if (v.* == .null) return error.InvalidJobPath;
        }
        if (std.mem.eql(u8, operation, "quality")) {
            if (obj.getPtr("device") == null) try jsonObjectPutString(allocator, obj, "device", "cpu");
            if (obj.getPtr("dtype") == null) try jsonObjectPutString(allocator, obj, "dtype", "float32");
            if (obj.getPtr("samples") == null) try jsonObjectPut(allocator, obj, "samples", .{ .integer = 8 });
            if (obj.getPtr("seq_len") == null) try jsonObjectPut(allocator, obj, "seq_len", .{ .integer = 2048 });
            if (obj.getPtr("max_kld") == null) try jsonObjectPut(allocator, obj, "max_kld", .null);
            if (obj.getPtr("max_ppl_ratio") == null) try jsonObjectPut(allocator, obj, "max_ppl_ratio", .null);
            if (obj.getPtr("excluded")) |ex| {
                if (ex.* == .null) {
                    try jsonObjectPut(allocator, obj, "excluded", .{ .array = try allocator.alloc(JsonValue, 0) });
                } else if (ex.* == .array) {
                    var resolved_list = try allocator.alloc(JsonValue, ex.array.len);
                    var filled: usize = 0;
                    errdefer {
                        for (resolved_list[0..filled]) |*item| item.deinit(allocator);
                        allocator.free(resolved_list);
                    }
                    for (ex.array) |item| {
                        const s = item.asString() orelse return error.InvalidJobRequest;
                        const resolved = try jobPathValue(allocator, io, s);
                        defer allocator.free(resolved);
                        resolved_list[filled] = try jsonString(allocator, resolved);
                        filled += 1;
                    }
                    try jsonObjectPut(allocator, obj, "excluded", .{ .array = resolved_list });
                } else return error.InvalidJobRequest;
            } else {
                try jsonObjectPut(allocator, obj, "excluded", .{ .array = try allocator.alloc(JsonValue, 0) });
            }
            const device_v = obj.getPtr("device").?;
            const device_str = device_v.asString() orelse return error.UnsupportedJobDevice;
            var device_list = std.ArrayList([]const u8).empty;
            defer device_list.deinit(allocator);
            var dit = std.mem.splitScalar(u8, device_str, ',');
            while (dit.next()) |part| try device_list.append(allocator, part);
            try addJobDevices(allocator, device_list.items, &resources, null, null);
        } else if (std.mem.eql(u8, operation, "portable")) {
            if (obj.getPtr("assets_from") == null) try jsonObjectPut(allocator, obj, "assets_from", .null);
        }
        for ([_][]const u8{ "path", "src", "out", "dst" }) |name| {
            const v = obj.getPtr(name) orelse continue;
            const s = v.asString() orelse continue;
            const res = try std.fmt.allocPrint(allocator, "path:{s}", .{s});
            defer allocator.free(res);
            try addUniqueResource(allocator, &resources, res);
        }
    }
    const sorted = try sortResources(allocator, &resources);
    resources = std.ArrayList([]u8).empty;
    return .{ .request = request, .resources = sorted };
}

const JobRegistry = struct {
    value: JsonValue,
};

fn jobRegistryDefault(allocator: std.mem.Allocator) !JobRegistry {
    var obj = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = obj };
        tmp.deinit(allocator);
    }
    try jsonObjectPut(allocator, &obj, "schema_version", .{ .integer = SCHEMA_VERSION });
    try jsonObjectPut(allocator, &obj, "jobs", .{ .object = JsonObject.empty });
    try jsonObjectPut(allocator, &obj, "leases", .{ .object = JsonObject.empty });
    return .{ .value = .{ .object = obj } };
}

fn loadJobRegistry(allocator: std.mem.Allocator, io: std.Io, root: []const u8) !JobRegistry {
    const path = try pathJoin(allocator, root, "jobs.json");
    defer allocator.free(path);
    if (!(try pathExists(io, allocator, path))) return try jobRegistryDefault(allocator);
    const bytes = readFileAlloc(io, allocator, path, 512 * 1024 * 1024) catch return error.InvalidJobRegistry;
    defer allocator.free(bytes);
    var value = parseJson(allocator, bytes) catch return error.InvalidJobRegistry;
    errdefer value.deinit(allocator);
    if (value != .object) return error.InvalidJobRegistry;
    const sv = value.getInteger("schema_version") orelse return error.InvalidJobRegistry;
    if (sv != SCHEMA_VERSION) {
        if (sv == 0) {
            value.deinit(allocator);
            return try jobRegistryDefault(allocator);
        }
        return error.UnsupportedJobsSchema;
    }
    const jobs = value.getPtr("jobs") orelse return error.InvalidJobRegistry;
    if (jobs.* != .object) return error.InvalidJobRegistry;
    const leases = value.getPtr("leases") orelse return error.InvalidJobRegistry;
    if (leases.* != .object) return error.InvalidJobRegistry;
    return .{ .value = value };
}

fn saveJobRegistry(allocator: std.mem.Allocator, io: std.Io, root: []const u8, reg: *const JobRegistry) !void {
    const path = try pathJoin(allocator, root, "jobs.json");
    defer allocator.free(path);
    try atomicWriteJson(allocator, io, path, &reg.value);
}

fn jsonFieldIsNull(v: *const JsonValue, key: []const u8) bool {
    const p = v.get(key) orelse return true;
    return p.* == .null;
}

fn jsonFieldFloat(v: *const JsonValue, key: []const u8) ?f64 {
    return v.getFloat(key);
}

fn jsonFieldInt(v: *const JsonValue, key: []const u8) ?i64 {
    return v.getInteger(key);
}

fn jobFindRow(reg: *JsonValue, job_id: []const u8) ?*JsonValue {
    const jobs = reg.getPtr("jobs") orelse return null;
    if (jobs.* != .object) return null;
    return jobs.object.getPtr(job_id);
}

fn jobRemoveLeases(allocator: std.mem.Allocator, reg: *JsonValue, job_id: []const u8) !void {
    const leases_ptr = reg.getPtr("leases") orelse return;
    if (leases_ptr.* != .object) return;
    var new_leases = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = new_leases };
        tmp.deinit(allocator);
    }
    var it = leases_ptr.object.iterator();
    while (it.next()) |entry| {
        const lease = entry.value_ptr;
        const holder = if (lease.* == .object) lease.getString("job_id") else null;
        if (holder != null and std.mem.eql(u8, holder.?, job_id)) continue;
        try jsonObjectPut(allocator, &new_leases, entry.key_ptr.*, try cloneJson(allocator, lease));
    }
    leases_ptr.deinit(allocator);
    leases_ptr.* = .{ .object = new_leases };
}


pub const JobStore = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    root: []u8,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, root_raw: []const u8) !JobStore {
        const resolved = pathValueResolveForRoot(allocator, io, root_raw) catch return error.InvalidPath;
        errdefer allocator.free(resolved);
        if (try statPath(allocator, io, resolved, true)) |st| {
            if (st.kind != .dir) return error.InvalidPath;
        }
        std.Io.Dir.cwd().createDirPath(io, resolved) catch return error.InvalidPath;
        const rz = try dupeZ(allocator, resolved);
        defer allocator.free(rz);
        _ = std.c.chmod(rz.ptr, 0o700);
        var store = JobStore{ .allocator = allocator, .io = io, .root = resolved };
        var reg = loadJobRegistry(allocator, io, resolved) catch |err| {
            store.deinit();
            return err;
        };
        defer reg.value.deinit(allocator);
        const path = try pathJoin(allocator, resolved, "jobs.json");
        defer allocator.free(path);
        if (!(try pathExists(io, allocator, path))) {
            var fresh = try jobRegistryDefault(allocator);
            defer fresh.value.deinit(allocator);
            try saveJobRegistry(allocator, io, resolved, &fresh);
        }
        return store;
    }

    pub fn deinit(self: *JobStore) void {
        self.allocator.free(self.root);
        self.* = undefined;
    }

    pub fn queuedJobIds(
        self: *JobStore,
        allocator: std.mem.Allocator,
        operation: ?[]const u8,
    ) ![][]u8 {
        var guard = try self.registryLock(allocator);
        defer guard.release();
        var reg = try loadJobRegistry(allocator, self.io, self.root);
        defer reg.value.deinit(allocator);
        const jobs = reg.value.getPtr("jobs") orelse return allocator.alloc([]u8, 0);
        if (jobs.* != .object) return error.InvalidJobRegistry;
        var ids = std.ArrayList([]u8).empty;
        errdefer {
            for (ids.items) |id| allocator.free(id);
            ids.deinit(allocator);
        }
        var it = jobs.object.iterator();
        while (it.next()) |entry| {
            const row = entry.value_ptr;
            const state = row.getString("state") orelse continue;
            if (!std.mem.eql(u8, state, "queued")) continue;
            if (operation) |op| {
                const row_op = row.getString("operation") orelse continue;
                if (!std.mem.eql(u8, row_op, op)) continue;
            }
            const jid = row.getString("job_id") orelse continue;
            try ids.append(allocator, try allocator.dupe(u8, jid));
        }
        std.mem.sort([]u8, ids.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);
        return try ids.toOwnedSlice(allocator);
    }

    pub fn failQueued(
        self: *JobStore,
        allocator: std.mem.Allocator,
        job_id: []const u8,
        error_type: []const u8,
        message: []const u8,
    ) !void {
        try validateJobId(job_id);
        var guard = try self.registryLock(allocator);
        defer guard.release();
        var reg = try loadJobRegistry(allocator, self.io, self.root);
        defer reg.value.deinit(allocator);
        const row = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
        if (rowIsTerminal(row)) return;
        var err_obj = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = err_obj };
            tmp.deinit(allocator);
        }
        try jsonObjectPutString(allocator, &err_obj, "type", error_type);
        try jsonObjectPutString(allocator, &err_obj, "message", message);
        const err_val = JsonValue{ .object = err_obj };
        if (!jsonFieldIsNull(row, "cancel_requested_at")) {
            try self.finishJob(allocator, &reg.value, row, "cancelled", null, &err_val, null);
        } else {
            try self.finishJob(allocator, &reg.value, row, "failed", null, &err_val, null);
        }
        try saveJobRegistry(allocator, self.io, self.root, &reg);
    }

    fn registryLock(self: *const JobStore, allocator: std.mem.Allocator) !LockGuard {
        const path = try pathJoin(allocator, self.root, ".jobs.lock");
        defer allocator.free(path);
        return LockGuard.acquireBlocking(self.io, path);
    }

    fn jobDir(self: *const JobStore, allocator: std.mem.Allocator, job_id: []const u8) ![]u8 {
        return pathJoin(allocator, self.root, job_id);
    }

    fn lockOwned(self: *const JobStore, allocator: std.mem.Allocator, path: []const u8) !bool {
        _ = allocator;
        var guard = LockGuard.acquire(self.io, path) catch |err| switch (err) {
            error.ResourceBusy => return true,
            else => return err,
        };
        guard.release();
        return false;
    }

    fn tryTakeLock(self: *const JobStore, path: []const u8) !?LockGuard {
        return LockGuard.acquire(self.io, path) catch |err| switch (err) {
            error.ResourceBusy => null,
            else => return err,
        };
    }

    fn rowIsTerminal(row: *const JsonValue) bool {
        const state = row.getString("state") orelse return false;
        return isTerminalState(state);
    }

    fn readReceipt(
        self: *const JobStore,
        allocator: std.mem.Allocator,
        row: *const JsonValue,
    ) !?JsonValue {
        const job_id = row.getString("job_id") orelse return null;
        const dir = try self.jobDir(allocator, job_id);
        defer allocator.free(dir);
        const path = try pathJoin(allocator, dir, "receipt.json");
        defer allocator.free(path);
        if (!(try pathIsFile(self.io, allocator, path))) return null;
        const bytes = readFileAlloc(self.io, allocator, path, MAX_EVENT_BYTES * 64) catch return null;
        defer allocator.free(bytes);
        var value = parseJson(allocator, bytes) catch return null;
        var keep = false;
        defer if (!keep) value.deinit(allocator);
    if (value != .object) return null;
    const sv = value.getInteger("schema_version") orelse return null;
        if (sv != SCHEMA_VERSION) return null;
        const rid = value.getString("job_id") orelse return null;
        if (!std.mem.eql(u8, rid, job_id)) return null;
        const sup_token = row.getString("supervisor_token") orelse return null;
        if (sup_token.len == 0) return null;
        const rtoken = value.getString("token") orelse return null;
        if (!std.mem.eql(u8, rtoken, sup_token)) return null;
        const state = value.getString("state") orelse return null;
        if (!std.mem.eql(u8, state, "succeeded") and !std.mem.eql(u8, state, "failed") and !std.mem.eql(u8, state, "interrupted")) return null;
        keep = true;
        return value;
    }

    fn isHexRun(s: []const u8, n: usize) bool {
        if (s.len != n) return false;
        for (s) |c| {
            if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
        }
        return true;
    }

    fn committedResult(
        self: *const JobStore,
        allocator: std.mem.Allocator,
        row: *const JsonValue,
        receipt: ?*const JsonValue,
    ) !?JsonValue {
        if (jsonFieldIsNull(row, "worker_started_at")) return null;
        if (receipt) |r| {
            if (r.* == .object) {
                const state = r.getString("state") orelse "";
                if (std.mem.eql(u8, state, "succeeded")) {
                    if (r.get("result")) |res| {
                        if (res.* == .object) return try cloneJson(allocator, res);
                    }
                }
            }
        }
        const operation = row.getString("operation") orelse return null;
        if (!std.mem.eql(u8, operation, "quantize")) return null;
        const job_id = row.getString("job_id") orelse return null;
        const dir = try self.jobDir(allocator, job_id);
        defer allocator.free(dir);
        const binding_path = try pathJoin(allocator, dir, "run-binding.json");
        defer allocator.free(binding_path);
        if (!(try pathIsFile(self.io, allocator, binding_path))) return null;
        const binding_bytes = readFileAlloc(self.io, allocator, binding_path, 64 * 1024 * 1024) catch return null;
        defer allocator.free(binding_bytes);
        var binding = parseJson(allocator, binding_bytes) catch return null;
        defer binding.deinit(allocator);
        if (binding != .object) return null;
        const bsv = binding.getInteger("schema_version") orelse return null;
        if (bsv != SCHEMA_VERSION) return null;
        const bjob = binding.getString("job_id") orelse return null;
        if (!std.mem.eql(u8, bjob, job_id)) return null;
        const sup_token = row.getString("supervisor_token") orelse return null;
        if (sup_token.len == 0) return null;
        const btoken = binding.getString("token") orelse return null;
        if (!std.mem.eql(u8, btoken, sup_token)) return null;
        const bwork = binding.getString("workdir") orelse return null;
        const req = row.get("request") orelse return null;
        if (req.* != .object) return null;
        const cfg = req.get("config") orelse return null;
        if (cfg.* != .object) return null;
        const req_work = cfg.getString("workdir") orelse return null;
        if (!std.mem.eql(u8, bwork, req_work)) return null;
        const run_id = binding.getString("run_id") orelse return null;
        if (!isHexRun(run_id, 64)) return null;
        const attempt_id = binding.getString("attempt_id") orelse return null;
        if (!isHexRun(attempt_id, 32)) return null;
        const manifest_path = try pathJoin(allocator, req_work, "run.json");
        defer allocator.free(manifest_path);
        if (!(try pathIsFile(self.io, allocator, manifest_path))) return null;
        const manifest_bytes = readFileAlloc(self.io, allocator, manifest_path, 256 * 1024 * 1024) catch return null;
        defer allocator.free(manifest_bytes);
        var manifest = parseJson(allocator, manifest_bytes) catch return null;
        defer manifest.deinit(allocator);
        if (manifest != .object) return null;
        const msv = manifest.getInteger("schema_version") orelse return null;
        if (msv != SCHEMA_VERSION) return null;
        const mrun = manifest.getString("run_id") orelse return null;
        if (!std.mem.eql(u8, mrun, run_id)) return null;
        const mattempt = manifest.getString("attempt_id") orelse return null;
        if (!std.mem.eql(u8, mattempt, attempt_id)) return null;
        const mstate = manifest.getString("state") orelse return null;
        if (!std.mem.eql(u8, mstate, "succeeded")) return null;
        const mcfg = manifest.get("config") orelse return null;
        if (mcfg.* != .object) return null;
        const mwork = mcfg.getString("workdir") orelse return null;
        if (!std.mem.eql(u8, mwork, req_work)) return null;
        const mres = manifest.get("result") orelse return null;
        if (mres.* != .object) return null;
        return try cloneJson(allocator, mres);
    }

    fn finishJob(
        self: *JobStore,
        allocator: std.mem.Allocator,
        reg: *JsonValue,
        row: *JsonValue,
        state: []const u8,
        result: ?*const JsonValue,
        error_val: ?*const JsonValue,
        returncode: ?i64,
    ) !void {
        if (rowIsTerminal(row)) return;
        const job_id = row.getString("job_id") orelse return error.InvalidJobRegistry;
        try jsonObjectPutString(allocator, &row.object, "state", state);
        if (result) |r| {
            try jsonObjectPut(allocator, &row.object, "result", try cloneJson(allocator, r));
        } else try jsonObjectPut(allocator, &row.object, "result", .null);
        if (error_val) |e| {
            try jsonObjectPut(allocator, &row.object, "error", try cloneJson(allocator, e));
        } else try jsonObjectPut(allocator, &row.object, "error", .null);
        if (returncode) |rc| {
            try jsonObjectPut(allocator, &row.object, "returncode", .{ .integer = rc });
        } else try jsonObjectPut(allocator, &row.object, "returncode", .null);
        try jsonObjectPut(allocator, &row.object, "updated_at", .{ .float = nowSeconds(self.io) });
        try jobRemoveLeases(allocator, reg, job_id);
        var ev = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = ev };
            tmp.deinit(allocator);
        }
        try jsonObjectPutString(allocator, &ev, "phase", "job");
        try jsonObjectPutString(allocator, &ev, "status", state);
        var ev_val = JsonValue{ .object = ev };
        try jobEventAppend(self, allocator, row, &ev_val);
    }

    fn reconcileUnowned(
        self: *JobStore,
        allocator: std.mem.Allocator,
        reg: *JsonValue,
        row: *JsonValue,
    ) !void {
        const job_id = row.getString("job_id") orelse return error.InvalidJobRegistry;
        if (rowIsTerminal(row)) {
            try jobRemoveLeases(allocator, reg, job_id);
            return;
        }
        var receipt = try self.readReceipt(allocator, row);
        defer if (receipt) |*r| r.deinit(allocator);
        var result = try self.committedResult(allocator, row, if (receipt) |*r| r else null);
        defer if (result) |*r| r.deinit(allocator);
        const returncode_val = jsonFieldInt(row, "returncode");
        if (result != null) {
            try self.finishJob(allocator, reg, row, "succeeded", &result.?, null, returncode_val);
            return;
        }
        if (!jsonFieldIsNull(row, "cancel_requested_at")) {
            var err_obj = JsonObject.empty;
            defer {
                var tmp = JsonValue{ .object = err_obj };
                tmp.deinit(allocator);
            }
            try jsonObjectPutString(allocator, &err_obj, "type", "Cancelled");
            try jsonObjectPutString(allocator, &err_obj, "message", "Cancellation requested; no worker retains ownership.");
            if (receipt) |r| {
                if (r.get("error")) |we| {
                    try jsonObjectPut(allocator, &err_obj, "worker_error", try cloneJson(allocator, we));
                } else try jsonObjectPut(allocator, &err_obj, "worker_error", .null);
            } else try jsonObjectPut(allocator, &err_obj, "worker_error", .null);
            var err_val = JsonValue{ .object = err_obj };
            try self.finishJob(allocator, reg, row, "cancelled", null, &err_val, null);
            return;
        }
        if (!jsonFieldIsNull(row, "worker_started_at")) {
            if (receipt) |r| {
                const rstate = r.getString("state") orelse "";
                if (std.mem.eql(u8, rstate, "failed") or std.mem.eql(u8, rstate, "interrupted")) {
                    try self.finishJob(allocator, reg, row, rstate, null, r.get("error"), returncode_val);
                    return;
                }
            }
            var err_obj = JsonObject.empty;
            defer {
                var tmp = JsonValue{ .object = err_obj };
                tmp.deinit(allocator);
            }
            try jsonObjectPutString(allocator, &err_obj, "type", "OwnershipLost");
            try jsonObjectPutString(allocator, &err_obj, "message", "Supervisor and worker ownership were lost without a matching committed result.");
            var err_val = JsonValue{ .object = err_obj };
            try self.finishJob(allocator, reg, row, "interrupted", null, &err_val, null);
        } else {
            try jobRemoveLeases(allocator, reg, job_id);
        }
    }

    fn startOrReconcile(self: *JobStore, allocator: std.mem.Allocator, job_id: []const u8) !void {
        {
            var guard = try self.registryLock(allocator);
            defer guard.release();
            var reg = try loadJobRegistry(allocator, self.io, self.root);
            defer reg.value.deinit(allocator);
            const row = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
            if (rowIsTerminal(row)) return;
        }
        const dir = try self.jobDir(allocator, job_id);
        defer allocator.free(dir);
        const sup_path = try pathJoin(allocator, dir, "supervisor.lock");
        defer allocator.free(sup_path);
        const worker_path = try pathJoin(allocator, dir, "worker.lock");
        defer allocator.free(worker_path);
        var sup_guard = try self.tryTakeLock(sup_path) orelse return;
        defer sup_guard.release();
        var worker_guard = try self.tryTakeLock(worker_path) orelse return;
        defer worker_guard.release();
        var guard = try self.registryLock(allocator);
        defer guard.release();
        var reg = try loadJobRegistry(allocator, self.io, self.root);
        defer reg.value.deinit(allocator);
        const row = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
        try self.reconcileUnowned(allocator, &reg.value, row);
        try saveJobRegistry(allocator, self.io, self.root, &reg);
    }

    pub fn submit(
        self: *JobStore,
        allocator: std.mem.Allocator,
        operation: []const u8,
        request: *const JsonValue,
        idempotency_key: []const u8,
    ) !JsonValue {
        if (idempotency_key.len == 0 or idempotency_key.len > 512) return error.InvalidIdempotencyKey;
        var visibility = try jobVisibilityObject(allocator);
        defer visibility.deinit(allocator);
        const submitted = try submissionDigest(allocator, self.io, operation, request, &visibility);
        // Re-check for exact submission outside the lock above and return status.
        var duplicate_id: ?[]u8 = null;
        defer if (duplicate_id) |id| allocator.free(id);
        {
            var guard = try self.registryLock(allocator);
            defer guard.release();
            var reg = try loadJobRegistry(allocator, self.io, self.root);
            defer reg.value.deinit(allocator);
            const jobs = reg.value.getPtr("jobs") orelse return error.InvalidJobRegistry;
            var it = jobs.object.iterator();
            while (it.next()) |entry| {
                const row = entry.value_ptr;
                if (row.* != .object) continue;
                const key = row.getString("idempotency_key") orelse continue;
                if (!std.mem.eql(u8, key, idempotency_key)) continue;
                const sd = row.getString("submission_digest") orelse continue;
                if (std.mem.eql(u8, sd, &submitted)) {
                    duplicate_id = try allocator.dupe(u8, row.getString("job_id").?);
                    break;
                }
            }
        }
        if (duplicate_id) |id| return try self.status(allocator, id, 0, MAX_STATUS_EVENTS);

        var prepared = try prepareJob(allocator, self.io, operation, request);
        defer prepared.deinit(allocator);
        var digest_obj = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = digest_obj };
            tmp.deinit(allocator);
        }
        try jsonObjectPutString(allocator, &digest_obj, "operation", operation);
        try jsonObjectPut(allocator, &digest_obj, "request", try cloneJson(allocator, &prepared.request));
        const resources_arr = try allocator.alloc(JsonValue, prepared.resources.len);
        for (prepared.resources, 0..) |r, i| resources_arr[i] = try jsonString(allocator, r);
        try jsonObjectPut(allocator, &digest_obj, "resources", .{ .array = resources_arr });
        var digest_val = JsonValue{ .object = digest_obj };
        const request_digest = try objectDigestHex(allocator, &digest_val);

        var job_id_copy: []u8 = undefined;
        {
            var guard = try self.registryLock(allocator);
            defer guard.release();
            var reg = try loadJobRegistry(allocator, self.io, self.root);
            defer reg.value.deinit(allocator);
            const jobs = reg.value.getPtr("jobs") orelse return error.InvalidJobRegistry;
            var existing_id: ?[]const u8 = null;
            var it = jobs.object.iterator();
            while (it.next()) |entry| {
                const row = entry.value_ptr;
                if (row.* != .object) continue;
                const key = row.getString("idempotency_key") orelse continue;
                if (!std.mem.eql(u8, key, idempotency_key)) continue;
                const rd = row.getString("request_digest") orelse "";
                if (!std.mem.eql(u8, rd, &request_digest)) return error.IdempotencyConflict;
                existing_id = row.getString("job_id") orelse return error.InvalidJobRegistry;
                break;
            }
            if (existing_id) |eid| {
                job_id_copy = try allocator.dupe(u8, eid);
            } else {
                const random = try randomHex(allocator, self.io, 16);
                defer allocator.free(random);
                job_id_copy = try std.fmt.allocPrint(allocator, "{s}{s}", .{ JOB_ID_PREFIX, random });
                errdefer allocator.free(job_id_copy);
                try validateJobId(job_id_copy);
                const dir = try self.jobDir(allocator, job_id_copy);
                defer allocator.free(dir);
                std.Io.Dir.cwd().createDirPath(self.io, dir) catch return error.InvalidJobRegistry;
                const dz = try dupeZ(allocator, dir);
                defer allocator.free(dz);
                _ = std.c.chmod(dz.ptr, 0o700);
                const now = nowSeconds(self.io);
                var row = JsonObject.empty;
                errdefer {
                    var tmp = JsonValue{ .object = row };
                    tmp.deinit(allocator);
                }
                try jsonObjectPut(allocator, &row, "schema_version", .{ .integer = SCHEMA_VERSION });
                try jsonObjectPutString(allocator, &row, "job_id", job_id_copy);
                try jsonObjectPutString(allocator, &row, "idempotency_key", idempotency_key);
                try jsonObjectPutString(allocator, &row, "request_digest", &request_digest);
                try jsonObjectPutString(allocator, &row, "submission_digest", &submitted);
                try jsonObjectPutString(allocator, &row, "operation", operation);
                try jsonObjectPut(allocator, &row, "request", try cloneJson(allocator, &prepared.request));
                const res_arr = try allocator.alloc(JsonValue, prepared.resources.len);
                for (prepared.resources, 0..) |r, i| res_arr[i] = try jsonString(allocator, r);
                try jsonObjectPut(allocator, &row, "resources", .{ .array = res_arr });
                try jsonObjectPut(allocator, &row, "visibility", try cloneJson(allocator, &visibility));
                try jsonObjectPutString(allocator, &row, "state", "queued");
                try jsonObjectPut(allocator, &row, "created_at", .{ .float = now });
                try jsonObjectPut(allocator, &row, "updated_at", .{ .float = now });
                try jsonObjectPut(allocator, &row, "result", .null);
                try jsonObjectPut(allocator, &row, "error", .null);
                try jsonObjectPut(allocator, &row, "event_cursor", .{ .integer = 0 });
                try jsonObjectPut(allocator, &row, "cancel_requested_at", .null);
                try jsonObjectPut(allocator, &row, "supervisor_token", .null);
                try jsonObjectPut(allocator, &row, "supervisor_pid", .null);
                try jsonObjectPut(allocator, &row, "supervisor_heartbeat", .null);
                try jsonObjectPut(allocator, &row, "worker_pid", .null);
                try jsonObjectPut(allocator, &row, "worker_heartbeat", .null);
                try jsonObjectPut(allocator, &row, "worker_started_at", .null);
                try jsonObjectPut(allocator, &row, "returncode", .null);
                try jsonObjectPut(allocator, &row, "events", .{ .array = try allocator.alloc(JsonValue, 0) });
                try jsonObjectPut(allocator, &jobs.object, job_id_copy, .{ .object = row });
                row = JsonObject.empty;
                const new_row = jobFindRow(&reg.value, job_id_copy).?;
                var ev = JsonObject.empty;
                defer {
                    var tmp = JsonValue{ .object = ev };
                    tmp.deinit(allocator);
                }
                try jsonObjectPutString(allocator, &ev, "phase", "job");
                try jsonObjectPutString(allocator, &ev, "status", "queued");
                var ev_val = JsonValue{ .object = ev };
                try jobEventAppend(self, allocator, new_row, &ev_val);
                try saveJobRegistry(allocator, self.io, self.root, &reg);
            }
        }
        defer allocator.free(job_id_copy);
        return try self.status(allocator, job_id_copy, 0, MAX_STATUS_EVENTS);
    }

    pub fn status(
        self: *JobStore,
        allocator: std.mem.Allocator,
        job_id: []const u8,
        cursor: i64,
        limit: i64,
    ) !JsonValue {
        try validateJobId(job_id);
        if (cursor < 0) return error.InvalidCursor;
        if (limit < 1 or limit > MAX_STATUS_EVENTS) return error.InvalidLimit;
        try self.startOrReconcile(allocator, job_id);

        var reg = blk: {
            var guard = try self.registryLock(allocator);
            defer guard.release();
            break :blk try loadJobRegistry(allocator, self.io, self.root);
        };
        defer reg.value.deinit(allocator);
        const row = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
        if (row.* != .object) return error.InvalidJobRegistry;

        const dir = try self.jobDir(allocator, job_id);
        defer allocator.free(dir);
        const sup_path = try pathJoin(allocator, dir, "supervisor.lock");
        defer allocator.free(sup_path);
        const worker_path = try pathJoin(allocator, dir, "worker.lock");
        defer allocator.free(worker_path);
        const supervisor_owned = try self.lockOwned(allocator, sup_path);
        const worker_owned = try self.lockOwned(allocator, worker_path);

        const events_ptr = row.getPtr("events") orelse return error.InvalidJobRegistry;
        if (events_ptr.* != .array) return error.InvalidJobRegistry;

        var oldest: ?i64 = null;
        for (events_ptr.array) |ev| {
            const c = ev.getInteger("cursor") orelse continue;
            if (oldest == null or c < oldest.?) oldest = c;
        }
        var selected = std.ArrayList(JsonValue).empty;
        defer {
            for (selected.items) |*v| v.deinit(allocator);
            selected.deinit(allocator);
        }
        var last_cursor: i64 = cursor;
        for (events_ptr.array) |ev| {
            const c = ev.getInteger("cursor") orelse continue;
            if (c <= cursor) continue;
            if (selected.items.len >= @as(usize, @intCast(limit))) break;
            const payload = ev.get("payload") orelse continue;
            if (payload.* != .object) continue;
            var merged = try cloneJson(allocator, payload);
            errdefer merged.deinit(allocator);
            try jsonObjectPut(allocator, &merged.object, "cursor", .{ .integer = c });
            const at = ev.getFloat("at") orelse 0.0;
            try jsonObjectPut(allocator, &merged.object, "at", .{ .float = at });
            try selected.append(allocator, merged);
            last_cursor = c;
        }

        var out = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = out };
            tmp.deinit(allocator);
        }
        try jsonObjectPut(allocator, &out, "schema_version", .{ .integer = SCHEMA_VERSION });
        try jsonObjectPutString(allocator, &out, "job_id", job_id);
        try jsonObjectPutString(allocator, &out, "state", row.getString("state") orelse "queued");
        try jsonObjectPutString(allocator, &out, "operation", row.getString("operation") orelse "");
        try jsonObjectPut(allocator, &out, "created_at", .{ .float = row.getFloat("created_at") orelse 0.0 });
        try jsonObjectPut(allocator, &out, "updated_at", .{ .float = row.getFloat("updated_at") orelse 0.0 });
        try jsonObjectPutString(allocator, &out, "request_digest", row.getString("request_digest") orelse "");
        if (row.get("returncode")) |rc| {
            try jsonObjectPut(allocator, &out, "returncode", try cloneJson(allocator, rc));
        } else try jsonObjectPut(allocator, &out, "returncode", .null);
        if (row.get("cancel_requested_at")) |cr| {
            try jsonObjectPut(allocator, &out, "cancel_requested_at", try cloneJson(allocator, cr));
        } else try jsonObjectPut(allocator, &out, "cancel_requested_at", .null);
        if (row.get("result")) |res| {
            try jsonObjectPut(allocator, &out, "result", try cloneJson(allocator, res));
        } else try jsonObjectPut(allocator, &out, "result", .null);
        if (row.get("error")) |errv| {
            try jsonObjectPut(allocator, &out, "error", try cloneJson(allocator, errv));
        } else try jsonObjectPut(allocator, &out, "error", .null);
        const events_arr = try allocator.alloc(JsonValue, selected.items.len);
        @memcpy(events_arr, selected.items);
        selected.clearRetainingCapacity();
        try jsonObjectPut(allocator, &out, "events", .{ .array = events_arr });
        try jsonObjectPut(allocator, &out, "next_cursor", .{ .integer = last_cursor });
        if (oldest) |o| {
            try jsonObjectPut(allocator, &out, "oldest_cursor", .{ .integer = o });
        } else try jsonObjectPut(allocator, &out, "oldest_cursor", .null);
        const final_cursor = row.getInteger("event_cursor") orelse 0;
        try jsonObjectPut(allocator, &out, "last_cursor", .{ .integer = final_cursor });
        try jsonObjectPut(allocator, &out, "events_truncated", .{ .boolean = oldest != null and cursor < oldest.? - 1 });
        var ownership = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = ownership };
            tmp.deinit(allocator);
        }
        try jsonObjectPut(allocator, &ownership, "supervisor", .{ .boolean = supervisor_owned });
        try jsonObjectPut(allocator, &ownership, "worker", .{ .boolean = worker_owned });
        const sup_hb = row.get("supervisor_heartbeat");
        if (sup_hb) |hb| {
            try jsonObjectPut(allocator, &ownership, "supervisor_heartbeat", try cloneJson(allocator, hb));
        } else try jsonObjectPut(allocator, &ownership, "supervisor_heartbeat", .null);
        const work_hb = row.get("worker_heartbeat");
        if (work_hb) |hb| {
            try jsonObjectPut(allocator, &ownership, "worker_heartbeat", try cloneJson(allocator, hb));
        } else try jsonObjectPut(allocator, &ownership, "worker_heartbeat", .null);
        const heartbeat_val = row.getFloat("supervisor_heartbeat");
        const stale = if (heartbeat_val) |hb| (nowSeconds(self.io) - hb) > HEARTBEAT_STALE else false;
        try jsonObjectPut(allocator, &ownership, "heartbeat_stale", .{ .boolean = stale });
        try jsonObjectPut(allocator, &ownership, "orphaned_worker", .{ .boolean = worker_owned and !supervisor_owned });
        try jsonObjectPut(allocator, &out, "ownership", .{ .object = ownership });
        const log_path = try pathJoin(allocator, dir, "worker.log");
        defer allocator.free(log_path);
        try jsonObjectPutString(allocator, &out, "log_path", log_path);
        return .{ .object = out };
    }

    pub fn cancel(self: *JobStore, allocator: std.mem.Allocator, job_id: []const u8) !JsonValue {
        try validateJobId(job_id);
        {
            var guard = try self.registryLock(allocator);
            defer guard.release();
            var reg = try loadJobRegistry(allocator, self.io, self.root);
            defer reg.value.deinit(allocator);
            const row = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
            if (!rowIsTerminal(row) and jsonFieldIsNull(row, "cancel_requested_at")) {
                const now = nowSeconds(self.io);
                try jsonObjectPutString(allocator, &row.object, "state", "cancelling");
                try jsonObjectPut(allocator, &row.object, "cancel_requested_at", .{ .float = now });
                try jsonObjectPut(allocator, &row.object, "updated_at", .{ .float = now });
                var ev = JsonObject.empty;
                defer {
                    var tmp = JsonValue{ .object = ev };
                    tmp.deinit(allocator);
                }
                try jsonObjectPutString(allocator, &ev, "phase", "job");
                try jsonObjectPutString(allocator, &ev, "status", "cancelling");
                var ev_val = JsonValue{ .object = ev };
                try jobEventAppend(self, allocator, row, &ev_val);
                try saveJobRegistry(allocator, self.io, self.root, &reg);
            }
        }
        var result = try self.status(allocator, job_id, 0, MAX_STATUS_EVENTS);
        errdefer result.deinit(allocator);
        const state = result.getString("state") orelse "";
        const cancellation = if (std.mem.eql(u8, state, "cancelled"))
            "cancelled"
        else if (!isTerminalState(state))
            "requested"
        else
            "already_finished";
        try jsonObjectPutString(allocator, &result.object, "cancellation", cancellation);
        return result;
    }

    pub fn emit(
        self: *JobStore,
        allocator: std.mem.Allocator,
        job_id: []const u8,
        token: []const u8,
        item: *const JsonValue,
    ) !void {
        try validateJobId(job_id);
        var guard = try self.registryLock(allocator);
        defer guard.release();
        var reg = try loadJobRegistry(allocator, self.io, self.root);
        defer reg.value.deinit(allocator);
        const row = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
        const tok = row.getString("supervisor_token") orelse return;
        if (!std.mem.eql(u8, tok, token) or rowIsTerminal(row)) return;
        try jobEventAppend(self, allocator, row, item);
        try saveJobRegistry(allocator, self.io, self.root, &reg);
    }

    fn isCancelRequested(self: *JobStore, allocator: std.mem.Allocator, job_id: []const u8) bool {
        var guard = self.registryLock(allocator) catch return false;
        defer guard.release();
        var reg = loadJobRegistry(allocator, self.io, self.root) catch return false;
        defer reg.value.deinit(allocator);
        const row = jobFindRow(&reg.value, job_id) orelse return false;
        return !jsonFieldIsNull(row, "cancel_requested_at");
    }

    fn jobResourcesConflict(left: []const u8, right: []const u8) bool {
        if (std.mem.eql(u8, left, right)) return true;
        if (!std.mem.startsWith(u8, left, "path:") or !std.mem.startsWith(u8, right, "path:")) return false;
        const a = left[5..];
        const b = right[5..];
        return (b.len > a.len and std.mem.startsWith(u8, b, a) and (std.mem.eql(u8, a, "/") or b[a.len] == '/')) or
            (a.len > b.len and std.mem.startsWith(u8, a, b) and (std.mem.eql(u8, b, "/") or a[b.len] == '/'));
    }

    pub fn acquireLeases(
        self: *JobStore,
        allocator: std.mem.Allocator,
        job_id: []const u8,
        token: []const u8,
    ) !bool {
        try validateJobId(job_id);
        var guard = try self.registryLock(allocator);
        defer guard.release();
        var reg = try loadJobRegistry(allocator, self.io, self.root);
        defer reg.value.deinit(allocator);
        const row = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
        const token_v = row.getString("supervisor_token") orelse return false;
        if (!std.mem.eql(u8, token_v, token) or rowIsTerminal(row) or !jsonFieldIsNull(row, "cancel_requested_at")) return false;
        const resources_v = row.get("resources") orelse return false;
        if (resources_v.* != .array) return false;
        var resources = std.ArrayList([]const u8).empty;
        defer resources.deinit(allocator);
        for (resources_v.array) |r| {
            if (r.asString()) |s| try resources.append(allocator, s);
        }
        // Reconcile holders with free ownership locks.
        const leases_ptr = reg.value.getPtr("leases") orelse return error.InvalidJobRegistry;
        var holder_ids = std.ArrayList([]u8).empty;
        defer {
            for (holder_ids.items) |h| allocator.free(h);
            holder_ids.deinit(allocator);
        }
        var lit = leases_ptr.object.iterator();
        while (lit.next()) |entry| {
            if (entry.value_ptr.* != .object) continue;
            const holder = entry.value_ptr.getString("job_id") orelse continue;
            if (std.mem.eql(u8, holder, job_id)) continue;
            var found = false;
            for (holder_ids.items) |h| {
                if (std.mem.eql(u8, h, holder)) {
                    found = true;
                    break;
                }
            }
            if (!found) try holder_ids.append(allocator, try allocator.dupe(u8, holder));
        }
        for (holder_ids.items) |holder_id| {
            const hdir = try self.jobDir(allocator, holder_id);
            defer allocator.free(hdir);
            const hsup_path = try pathJoin(allocator, hdir, "supervisor.lock");
            defer allocator.free(hsup_path);
            var sup_guard = try self.tryTakeLock(hsup_path) orelse continue;
            defer sup_guard.release();
            const hwork_path = try pathJoin(allocator, hdir, "worker.lock");
            defer allocator.free(hwork_path);
            var work_guard = try self.tryTakeLock(hwork_path) orelse continue;
            defer work_guard.release();
            if (jobFindRow(&reg.value, holder_id)) |holder_row| {
                try self.reconcileUnowned(allocator, &reg.value, holder_row);
            }
        }
        const leases_now = reg.value.getPtr("leases") orelse return error.InvalidJobRegistry;
        var conflict = false;
        var check_it = leases_now.object.iterator();
        while (check_it.next()) |entry| {
            if (entry.value_ptr.* != .object) continue;
            const holder = entry.value_ptr.getString("job_id") orelse continue;
            if (std.mem.eql(u8, holder, job_id)) continue;
            for (resources.items) |res| {
                if (jobResourcesConflict(res, entry.key_ptr.*)) {
                    conflict = true;
                    break;
                }
            }
            if (conflict) break;
        }
        if (conflict) {
            try saveJobRegistry(allocator, self.io, self.root, &reg);
            return false;
        }
        for (resources.items) |res| {
            const leases_map = reg.value.getPtr("leases").?;
            if (leases_map.object.getPtr(res) == null) {
                var lease = JsonObject.empty;
                errdefer {
                    var tmp = JsonValue{ .object = lease };
                    tmp.deinit(allocator);
                }
                try jsonObjectPutString(allocator, &lease, "job_id", job_id);
                try jsonObjectPut(allocator, &lease, "acquired_at", .{ .float = nowSeconds(self.io) });
                try jsonObjectPut(allocator, &leases_map.object, res, .{ .object = lease });
            }
        }
        try saveJobRegistry(allocator, self.io, self.root, &reg);
        return true;
    }

    pub fn heartbeat(
        self: *JobStore,
        allocator: std.mem.Allocator,
        job_id: []const u8,
        token: []const u8,
        role: []const u8,
    ) !JsonValue {
        try validateJobId(job_id);
        if (!std.mem.eql(u8, role, "supervisor") and !std.mem.eql(u8, role, "worker")) return error.InvalidRole;
        var guard = try self.registryLock(allocator);
        defer guard.release();
        var reg = try loadJobRegistry(allocator, self.io, self.root);
        defer reg.value.deinit(allocator);
        const row = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
        const row_token = row.getString("supervisor_token");
        if (row_token != null and std.mem.eql(u8, row_token.?, token)) {
            const now = nowSeconds(self.io);
            if (std.mem.eql(u8, role, "supervisor")) {
                try jsonObjectPut(allocator, &row.object, "supervisor_heartbeat", .{ .float = now });
            } else {
                try jsonObjectPut(allocator, &row.object, "worker_heartbeat", .{ .float = now });
            }
            try saveJobRegistry(allocator, self.io, self.root, &reg);
        }
        return try cloneJson(allocator, row);
    }
};

fn pathValueResolveForRoot(allocator: std.mem.Allocator, io: std.Io, raw: []const u8) ![]u8 {
    if (raw.len == 0) return error.InvalidPath;
    var expanded: []u8 = undefined;
    if (std.mem.eql(u8, raw, "~") or std.mem.startsWith(u8, raw, "~/")) {
        const home = envGet("HOME") orelse return error.InvalidPath;
        if (std.mem.eql(u8, raw, "~")) {
            expanded = try allocator.dupe(u8, home);
        } else {
            expanded = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ home, raw[2..] });
        }
    } else {
        expanded = try allocator.dupe(u8, raw);
    }
    defer allocator.free(expanded);
    return resolvePathAlloc(allocator, io, expanded, false);
}

fn jobEventAppend(
    self: *JobStore,
    allocator: std.mem.Allocator,
    row: *JsonValue,
    item: *const JsonValue,
) !void {
    if (item.* != .object) return error.InvalidJobEvent;
    var payload_source = try cloneJson(allocator, item);
    defer payload_source.deinit(allocator);
    {
        const compact = try jsonToCompactAlloc(allocator, item);
        defer allocator.free(compact);
        if (compact.len > MAX_EVENT_BYTES) {
            const cap = MAX_EVENT_BYTES / 8;
            const raw = compact[0..@min(compact.len, cap)];
            var valid_len = raw.len;
            while (valid_len > 0 and !std.unicode.utf8ValidateSlice(raw[0..valid_len])) valid_len -= 1;
            var trunc = JsonObject.empty;
            errdefer {
                var tmp = JsonValue{ .object = trunc };
                tmp.deinit(allocator);
            }
            try jsonObjectPutString(allocator, &trunc, "phase", "log");
            try jsonObjectPutString(allocator, &trunc, "status", "message");
            try jsonObjectPut(allocator, &trunc, "truncated", .{ .boolean = true });
            try jsonObjectPutString(allocator, &trunc, "message", raw[0..valid_len]);
            payload_source.deinit(allocator);
            payload_source = .{ .object = trunc };
            trunc = JsonObject.empty;
        }
    }
    const now = nowSeconds(self.io);
    const cursor = (row.getInteger("event_cursor") orelse 0) + 1;
    try jsonObjectPut(allocator, &row.object, "event_cursor", .{ .integer = cursor });
    try jsonObjectPut(allocator, &row.object, "updated_at", .{ .float = now });
    var record = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = record };
        tmp.deinit(allocator);
    }
    try jsonObjectPut(allocator, &record, "cursor", .{ .integer = cursor });
    try jsonObjectPut(allocator, &record, "at", .{ .float = now });
    try jsonObjectPut(allocator, &record, "payload", payload_source);
    payload_source = .null;
    const events_ptr = row.getPtr("events") orelse return error.InvalidJobRegistry;
    if (events_ptr.* != .array) return error.InvalidJobRegistry;
    const old = events_ptr.array;
    const with_new = try allocator.alloc(JsonValue, old.len + 1);
    @memcpy(with_new[0..old.len], old);
    with_new[old.len] = .{ .object = record };
    record = JsonObject.empty;
    allocator.free(old);
    if (with_new.len > MAX_EVENTS) {
        const excess = with_new.len - MAX_EVENTS;
        for (with_new[0..excess]) |*v| v.deinit(allocator);
        const kept = try allocator.alloc(JsonValue, MAX_EVENTS);
        @memcpy(kept, with_new[excess..]);
        allocator.free(with_new);
        events_ptr.* = .{ .array = kept };
    } else {
        events_ptr.* = .{ .array = with_new };
    }
}

// ---------------------------------------------------------------------------
// Job worker: supervision, ownership checks, progress emission, exit publish
// ---------------------------------------------------------------------------

pub const JobDispatcher = struct {
    context: ?*anyopaque = null,
    dispatch: *const fn (
        context: ?*anyopaque,
        allocator: std.mem.Allocator,
        io: std.Io,
        store: *JobStore,
        job_id: []const u8,
        operation: []const u8,
        request: *const JsonValue,
        progress: *Progress,
    ) anyerror!JsonValue,
};

pub const JobRunOptions = struct {
    lease_poll_limit: usize = 1,
    lease_poll_sleep_ms: u64 = 0,
    lock_poll_limit: usize = 1,
    lock_poll_sleep_ms: u64 = 0,
};

const WorkerEmitState = struct {
    store: *JobStore,
    allocator: std.mem.Allocator,
    job_id: []const u8,
    token: []const u8,
    operation: []const u8,
    workdir: ?[]const u8,
    cancelled: bool = false,
    fatal: bool = false,
    fatal_type_buf: [96]u8 = undefined,
    fatal_type_len: usize = 0,
    fatal_msg_buf: [512]u8 = undefined,
    fatal_msg_len: usize = 0,

    fn setFatal(self: *WorkerEmitState, typ: []const u8, msg: []const u8) void {
        self.fatal = true;
        const tl = @min(typ.len, self.fatal_type_buf.len);
        @memcpy(self.fatal_type_buf[0..tl], typ[0..tl]);
        self.fatal_type_len = tl;
        const ml = @min(msg.len, self.fatal_msg_buf.len);
        @memcpy(self.fatal_msg_buf[0..ml], msg[0..ml]);
        self.fatal_msg_len = ml;
    }

    fn fatalType(self: *const WorkerEmitState) []const u8 {
        return self.fatal_type_buf[0..self.fatal_type_len];
    }

    fn fatalMessage(self: *const WorkerEmitState) []const u8 {
        return self.fatal_msg_buf[0..self.fatal_msg_len];
    }
};

fn workerProgressSink(ctx_opt: ?*anyopaque, item: *const JsonValue) void {
    const ctx: *WorkerEmitState = @ptrCast(@alignCast(ctx_opt.?));
    if (ctx.cancelled or ctx.fatal) return;
    if (ctx.store.isCancelRequested(ctx.allocator, ctx.job_id)) {
        ctx.cancelled = true;
        return;
    }
    if (std.mem.eql(u8, ctx.operation, "quantize")) {
        const phase = item.getString("phase") orelse "";
        const status = item.getString("status") orelse "";
        if (std.mem.eql(u8, phase, "run") and
            (std.mem.eql(u8, status, "running") or std.mem.eql(u8, status, "reused")))
        {
            const item_workdir = item.getString("workdir") orelse {
                ctx.setFatal("KeyError", "workdir");
                return;
            };
            if (ctx.workdir) |wd| {
                if (!std.mem.eql(u8, item_workdir, wd)) {
                    ctx.setFatal("ValueError", "run progress does not match the job workdir");
                    return;
                }
            }
            const run_id = item.getString("run_id") orelse {
                ctx.setFatal("KeyError", "run_id");
                return;
            };
            const attempt_id = item.getString("attempt_id") orelse {
                ctx.setFatal("KeyError", "attempt_id");
                return;
            };
            const dir = ctx.store.jobDir(ctx.allocator, ctx.job_id) catch |err| {
                ctx.setFatal("JobStoreError", @errorName(err));
                return;
            };
            defer ctx.allocator.free(dir);
            const binding_path = pathJoin(ctx.allocator, dir, "run-binding.json") catch |err| {
                ctx.setFatal("JobStoreError", @errorName(err));
                return;
            };
            defer ctx.allocator.free(binding_path);
            var binding = JsonObject.empty;
            defer {
                var tmp = JsonValue{ .object = binding };
                tmp.deinit(ctx.allocator);
            }
            jsonObjectPut(ctx.allocator, &binding, "schema_version", .{ .integer = SCHEMA_VERSION }) catch return;
            jsonObjectPutString(ctx.allocator, &binding, "job_id", ctx.job_id) catch return;
            jsonObjectPutString(ctx.allocator, &binding, "token", ctx.token) catch return;
            jsonObjectPutString(ctx.allocator, &binding, "workdir", item_workdir) catch return;
            jsonObjectPutString(ctx.allocator, &binding, "run_id", run_id) catch return;
            jsonObjectPutString(ctx.allocator, &binding, "attempt_id", attempt_id) catch return;
            var binding_val = JsonValue{ .object = binding };
            atomicWriteJson(ctx.allocator, ctx.store.io, binding_path, &binding_val) catch |err| {
                ctx.setFatal("OSError", @errorName(err));
                return;
            };
        }
    }
    ctx.store.emit(ctx.allocator, ctx.job_id, ctx.token, item) catch |err| {
        ctx.setFatal("JobStoreError", @errorName(err));
        return;
    };
}

fn ensureJobLogFiles(store: *JobStore, allocator: std.mem.Allocator, dir: []const u8) !void {
    const worker_log = try pathJoin(allocator, dir, "worker.log");
    defer allocator.free(worker_log);
    if (!(try pathExists(store.io, allocator, worker_log))) {
        try atomicWriteFile(store.io, worker_log, "");
    }
    const supervisor_log = try pathJoin(allocator, dir, "supervisor.log");
    defer allocator.free(supervisor_log);
    if (!(try pathExists(store.io, allocator, supervisor_log))) {
        try atomicWriteFile(store.io, supervisor_log, "");
    }
}

fn setWorkerError(allocator: std.mem.Allocator, slot: *?JsonValue, typ: []const u8, message: []const u8) !void {
    if (slot.*) |*old| old.deinit(allocator);
    var obj = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = obj };
        tmp.deinit(allocator);
    }
    try jsonObjectPutString(allocator, &obj, "type", typ);
    try jsonObjectPutString(allocator, &obj, "message", message);
    slot.* = .{ .object = obj };
}

fn workerCheckOwnership(
    store: *JobStore,
    allocator: std.mem.Allocator,
    job_id: []const u8,
    token: []const u8,
    worker_guard: *const LockGuard,
    worker_path: []const u8,
) !void {
    const lock_stat = try statPath(allocator, store.io, worker_path, false) orelse return error.OwnerMismatch;
    const file_stat = try worker_guard.file.stat(store.io);
    const file_ino: u64 = @intCast(file_stat.inode);
    if (lock_stat.ino != file_ino) return error.OwnerMismatch;
    var guard = try store.registryLock(allocator);
    defer guard.release();
    var reg = try loadJobRegistry(allocator, store.io, store.root);
    defer reg.value.deinit(allocator);
    const row = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
    const tok = row.getString("supervisor_token") orelse return error.OwnerMismatch;
    if (!std.mem.eql(u8, tok, token) or JobStore.rowIsTerminal(row)) return error.OwnerMismatch;
    if (jsonFieldIsNull(row, "worker_started_at")) return error.OwnerMismatch;
}

fn quantizeManifestSucceeded(
    store: *JobStore,
    allocator: std.mem.Allocator,
    workdir: ?[]const u8,
) bool {
    const wd = workdir orelse return false;
    const path = pathJoin(allocator, wd, "run.json") catch return false;
    defer allocator.free(path);
    if (!(pathIsFile(store.io, allocator, path) catch return false)) return false;
    const bytes = readFileAlloc(store.io, allocator, path, 256 * 1024 * 1024) catch return false;
    defer allocator.free(bytes);
    var manifest = parseJson(allocator, bytes) catch return false;
    defer manifest.deinit(allocator);
    if (manifest != .object) return false;
    const state = manifest.getString("state") orelse return false;
    return std.mem.eql(u8, state, "succeeded");
}

fn publishJobExit(
    store: *JobStore,
    allocator: std.mem.Allocator,
    job_id: []const u8,
    token: []const u8,
    returncode: i64,
) !void {
    var guard = try store.registryLock(allocator);
    defer guard.release();
    var reg = try loadJobRegistry(allocator, store.io, store.root);
    defer reg.value.deinit(allocator);
    const row = jobFindRow(&reg.value, job_id) orelse return;
    const tok = row.getString("supervisor_token") orelse return;
    if (!std.mem.eql(u8, tok, token)) return;
    const cancelled = !jsonFieldIsNull(row, "cancel_requested_at");
    var receipt = try store.readReceipt(allocator, row);
    defer if (receipt) |*r| r.deinit(allocator);
    var result = try store.committedResult(allocator, row, if (receipt) |*r| r else null);
    defer if (result) |*r| r.deinit(allocator);
    if (result != null) {
        try store.finishJob(allocator, &reg.value, row, "succeeded", &result.?, null, returncode);
        try saveJobRegistry(allocator, store.io, store.root, &reg);
        return;
    }
    if (cancelled) {
        var err_obj = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = err_obj };
            tmp.deinit(allocator);
        }
        try jsonObjectPutString(allocator, &err_obj, "type", "Cancelled");
        try jsonObjectPutString(allocator, &err_obj, "message", "Cancellation requested and worker exit witnessed.");
        if (receipt) |r| {
            if (r.get("error")) |we| {
                try jsonObjectPut(allocator, &err_obj, "worker_error", try cloneJson(allocator, we));
            } else try jsonObjectPut(allocator, &err_obj, "worker_error", .null);
        } else try jsonObjectPut(allocator, &err_obj, "worker_error", .null);
        var err_val = JsonValue{ .object = err_obj };
        try store.finishJob(allocator, &reg.value, row, "cancelled", null, &err_val, returncode);
        try saveJobRegistry(allocator, store.io, store.root, &reg);
        return;
    }
    if (receipt) |r| {
        const rstate = r.getString("state") orelse "";
        if (std.mem.eql(u8, rstate, "failed") or std.mem.eql(u8, rstate, "interrupted")) {
            try store.finishJob(allocator, &reg.value, row, rstate, null, r.get("error"), returncode);
            try saveJobRegistry(allocator, store.io, store.root, &reg);
            return;
        }
    }
    var err_obj = JsonObject.empty;
    defer {
        var tmp = JsonValue{ .object = err_obj };
        tmp.deinit(allocator);
    }
    try jsonObjectPutString(allocator, &err_obj, "type", "WorkerExited");
    try jsonObjectPutString(allocator, &err_obj, "message", "Worker exited without a matching successful result.");
    try jsonObjectPut(allocator, &err_obj, "returncode", .{ .integer = returncode });
    var err_val = JsonValue{ .object = err_obj };
    try store.finishJob(allocator, &reg.value, row, "interrupted", null, &err_val, returncode);
    try saveJobRegistry(allocator, store.io, store.root, &reg);
}

fn runWorkerLifecycle(
    store: *JobStore,
    allocator: std.mem.Allocator,
    io: std.Io,
    job_id: []const u8,
    token: []const u8,
    dispatcher: JobDispatcher,
    worker_guard: *const LockGuard,
    worker_path: []const u8,
) !void {
    try workerCheckOwnership(store, allocator, job_id, token, worker_guard, worker_path);
    var operation: []u8 = undefined;
    var request: JsonValue = undefined;
    var workdir_owned: ?[]u8 = null;
    {
        var guard = try store.registryLock(allocator);
        defer guard.release();
        var reg = try loadJobRegistry(allocator, store.io, store.root);
        defer reg.value.deinit(allocator);
        const row = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
        const op = row.getString("operation") orelse return error.InvalidJobRegistry;
        operation = try allocator.dupe(u8, op);
        const req = row.get("request") orelse return error.InvalidJobRegistry;
        request = try cloneJson(allocator, req);
        if (std.mem.eql(u8, operation, "quantize")) {
            if (request == .object) {
                if (request.get("config")) |cfg| {
                    if (cfg.* == .object) {
                        if (cfg.getString("workdir")) |wd| workdir_owned = try allocator.dupe(u8, wd);
                    }
                }
            }
        }
    }
    defer allocator.free(operation);
    defer request.deinit(allocator);
    defer if (workdir_owned) |wd| allocator.free(wd);

    var emit_ctx = WorkerEmitState{
        .store = store,
        .allocator = allocator,
        .job_id = job_id,
        .token = token,
        .operation = operation,
        .workdir = workdir_owned,
    };
    var progress = Progress.initWithSink(io, workerProgressSink, &emit_ctx, true, true);
    var worker_hb: ?JsonValue = store.heartbeat(allocator, job_id, token, "worker") catch null;
    if (worker_hb) |*hb| hb.deinit(allocator);

    var started = JsonObject.empty;
    defer {
        var tmp = JsonValue{ .object = started };
        tmp.deinit(allocator);
    }
    {
        const pid: i64 = @intCast(std.c.getpid());
        jsonObjectPut(allocator, &started, "pid", .{ .integer = pid }) catch {};
    }
    {
        var started_item = progress.event(allocator, "worker", "started", &started) catch null;
        if (started_item) |*si| si.deinit(allocator);
    }

    var result_value: ?JsonValue = null;
    defer if (result_value) |*v| v.deinit(allocator);
    var error_value: ?JsonValue = null;
    defer if (error_value) |*v| v.deinit(allocator);
    var receipt_state: []const u8 = "failed";
    var return_code: i64 = 1;

    if (emit_ctx.cancelled) {
        receipt_state = "interrupted";
        try setWorkerError(allocator, &error_value, "KeyboardInterrupt", "job cancellation requested");
    } else if (emit_ctx.fatal) {
        receipt_state = "failed";
        try setWorkerError(allocator, &error_value, emit_ctx.fatalType(), emit_ctx.fatalMessage());
    } else if (dispatcher.dispatch(dispatcher.context, allocator, io, store, job_id, operation, &request, &progress)) |result| {
        if (emit_ctx.cancelled) {
            var res = result;
            res.deinit(allocator);
            receipt_state = "interrupted";
            try setWorkerError(allocator, &error_value, "KeyboardInterrupt", "job cancellation requested");
        } else if (emit_ctx.fatal) {
            var res = result;
            res.deinit(allocator);
            receipt_state = "failed";
            try setWorkerError(allocator, &error_value, emit_ctx.fatalType(), emit_ctx.fatalMessage());
        } else if (std.mem.eql(u8, operation, "quantize") and !quantizeManifestSucceeded(store, allocator, workdir_owned)) {
            var res = result;
            res.deinit(allocator);
            receipt_state = "failed";
            try setWorkerError(allocator, &error_value, "RuntimeError", "quantization returned without a completed run manifest");
        } else {
            result_value = result;
            receipt_state = "succeeded";
            return_code = 0;
        }
    } else |err| {
        if (emit_ctx.cancelled or std.mem.eql(u8, @errorName(err), "Cancelled")) {
            receipt_state = "interrupted";
            try setWorkerError(allocator, &error_value, "KeyboardInterrupt", "job cancellation requested");
        } else if (emit_ctx.fatal) {
            receipt_state = "failed";
            try setWorkerError(allocator, &error_value, emit_ctx.fatalType(), emit_ctx.fatalMessage());
        } else {
            receipt_state = "failed";
            try setWorkerError(allocator, &error_value, @errorName(err), @errorName(err));
        }
    }

    const dir = try store.jobDir(allocator, job_id);
    defer allocator.free(dir);
    const receipt_path = try pathJoin(allocator, dir, "receipt.json");
    defer allocator.free(receipt_path);
    var receipt = JsonObject.empty;
    defer {
        var tmp = JsonValue{ .object = receipt };
        tmp.deinit(allocator);
    }
    try jsonObjectPut(allocator, &receipt, "schema_version", .{ .integer = SCHEMA_VERSION });
    try jsonObjectPutString(allocator, &receipt, "job_id", job_id);
    try jsonObjectPutString(allocator, &receipt, "token", token);
    try jsonObjectPutString(allocator, &receipt, "state", receipt_state);
    if (result_value) |*res| {
        try jsonObjectPut(allocator, &receipt, "result", try cloneJson(allocator, res));
    } else try jsonObjectPut(allocator, &receipt, "result", .null);
    if (error_value) |*errv| {
        try jsonObjectPut(allocator, &receipt, "error", try cloneJson(allocator, errv));
    } else try jsonObjectPut(allocator, &receipt, "error", .null);
    try jsonObjectPut(allocator, &receipt, "finished_at", .{ .float = nowSeconds(io) });
    var receipt_val = JsonValue{ .object = receipt };
    try atomicWriteJson(allocator, io, receipt_path, &receipt_val);
    try publishJobExit(store, allocator, job_id, token, return_code);
}

pub fn superviseJob(
    store: *JobStore,
    allocator: std.mem.Allocator,
    io: std.Io,
    job_id: []const u8,
    dispatcher: JobDispatcher,
    options: JobRunOptions,
) !i64 {
    try validateJobId(job_id);
    {
        var guard = try store.registryLock(allocator);
        defer guard.release();
        var reg = try loadJobRegistry(allocator, io, store.root);
        defer reg.value.deinit(allocator);
        const row = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
        if (JobStore.rowIsTerminal(row)) return 0;
    }
    const dir = try store.jobDir(allocator, job_id);
    defer allocator.free(dir);
    try ensureJobLogFiles(store, allocator, dir);
    const sup_path = try pathJoin(allocator, dir, "supervisor.lock");
    defer allocator.free(sup_path);
    const worker_path = try pathJoin(allocator, dir, "worker.lock");
    defer allocator.free(worker_path);
    var sup_guard: ?LockGuard = null;
    var lock_attempts: usize = 0;
    while (sup_guard == null) : (lock_attempts += 1) {
        sup_guard = try store.tryTakeLock(sup_path);
        if (sup_guard != null) break;
        if (lock_attempts + 1 >= options.lock_poll_limit) return 1;
        if (options.lock_poll_sleep_ms > 0) {
            io.sleep(std.Io.Duration.fromMilliseconds(@intCast(options.lock_poll_sleep_ms)), .awake) catch {};
        }
    }
    var sup_guard_owned = sup_guard.?;
    defer sup_guard_owned.release();
    {
        var w = try store.tryTakeLock(worker_path) orelse return 1;
        w.release();
    }
    const token = try randomHex(allocator, io, 16);
    defer allocator.free(token);
    {
        var guard = try store.registryLock(allocator);
        defer guard.release();
        var reg = try loadJobRegistry(allocator, io, store.root);
        defer reg.value.deinit(allocator);
        const row = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
        try store.reconcileUnowned(allocator, &reg.value, row);
        const row2 = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
        if (JobStore.rowIsTerminal(row2)) {
            try saveJobRegistry(allocator, io, store.root, &reg);
            return 0;
        }
        const now = nowSeconds(io);
        try jsonObjectPutString(allocator, &row2.object, "supervisor_token", token);
        try jsonObjectPut(allocator, &row2.object, "supervisor_heartbeat", .{ .float = now });
        try jsonObjectPut(allocator, &row2.object, "updated_at", .{ .float = now });
        try saveJobRegistry(allocator, io, store.root, &reg);
    }

    var acquired = false;
    var attempts: usize = 0;
    while (true) : (attempts += 1) {
        {
            var guard = try store.registryLock(allocator);
            defer guard.release();
            var reg = try loadJobRegistry(allocator, io, store.root);
            defer reg.value.deinit(allocator);
            const row = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
            const tok = row.getString("supervisor_token") orelse return 0;
            if (!std.mem.eql(u8, tok, token) or JobStore.rowIsTerminal(row)) return 0;
            try jsonObjectPut(allocator, &row.object, "supervisor_heartbeat", .{ .float = nowSeconds(io) });
            if (!jsonFieldIsNull(row, "cancel_requested_at")) {
                var err_obj = JsonObject.empty;
                defer {
                    var tmp = JsonValue{ .object = err_obj };
                    tmp.deinit(allocator);
                }
                try jsonObjectPutString(allocator, &err_obj, "type", "Cancelled");
                try jsonObjectPutString(allocator, &err_obj, "message", "Stopped before launching a worker.");
                var err_val = JsonValue{ .object = err_obj };
                try store.finishJob(allocator, &reg.value, row, "cancelled", null, &err_val, null);
                try saveJobRegistry(allocator, io, store.root, &reg);
                return 0;
            }
            try saveJobRegistry(allocator, io, store.root, &reg);
        }
        if (try store.acquireLeases(allocator, job_id, token)) {
            acquired = true;
            break;
        }
        if (attempts + 1 >= options.lease_poll_limit) break;
        if (options.lease_poll_sleep_ms > 0) {
            io.sleep(std.Io.Duration.fromMilliseconds(@intCast(options.lease_poll_sleep_ms)), .awake) catch {};
        }
    }
    if (!acquired) {
        var guard = try store.registryLock(allocator);
        defer guard.release();
        var reg = try loadJobRegistry(allocator, io, store.root);
        defer reg.value.deinit(allocator);
        const row = jobFindRow(&reg.value, job_id) orelse return 0;
        const tok = row.getString("supervisor_token") orelse return 0;
        if (std.mem.eql(u8, tok, token) and !JobStore.rowIsTerminal(row)) {
            try jsonObjectPut(allocator, &row.object, "supervisor_token", .null);
            try jsonObjectPut(allocator, &row.object, "supervisor_heartbeat", .null);
            try jsonObjectPut(allocator, &row.object, "updated_at", .{ .float = nowSeconds(io) });
            try saveJobRegistry(allocator, io, store.root, &reg);
        }
        return 0;
    }
    var worker_guard = try store.tryTakeLock(worker_path) orelse return 1;
    defer worker_guard.release();
    {
        var guard = try store.registryLock(allocator);
        defer guard.release();
        var reg = try loadJobRegistry(allocator, io, store.root);
        defer reg.value.deinit(allocator);
        const row = jobFindRow(&reg.value, job_id) orelse return error.UnknownJob;
        const tok = row.getString("supervisor_token") orelse return 0;
        if (!std.mem.eql(u8, tok, token) or JobStore.rowIsTerminal(row)) return 0;
        if (!jsonFieldIsNull(row, "cancel_requested_at")) {
            try store.finishJob(allocator, &reg.value, row, "cancelled", null, null, null);
            try saveJobRegistry(allocator, io, store.root, &reg);
            return 0;
        }
        const now = nowSeconds(io);
        try jsonObjectPutString(allocator, &row.object, "state", "running");
        try jsonObjectPut(allocator, &row.object, "worker_started_at", .{ .float = now });
        try jsonObjectPut(allocator, &row.object, "updated_at", .{ .float = now });
        try jsonObjectPut(allocator, &row.object, "supervisor_heartbeat", .{ .float = now });
        try jsonObjectPut(allocator, &row.object, "worker_heartbeat", .{ .float = now });
        var ev = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = ev };
            tmp.deinit(allocator);
        }
        try jsonObjectPutString(allocator, &ev, "phase", "job");
        try jsonObjectPutString(allocator, &ev, "status", "running");
        var ev_val = JsonValue{ .object = ev };
        try jobEventAppend(store, allocator, row, &ev_val);
        try saveJobRegistry(allocator, io, store.root, &reg);
    }
    try runWorkerLifecycle(store, allocator, io, job_id, token, dispatcher, &worker_guard, worker_path);
    return 0;
}

fn testEnsureDir(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !void {
    std.Io.Dir.cwd().createDirPath(io, path) catch return error.TestMakeDirFailed;
    _ = allocator;
}

fn testWriteFile(io: std.Io, path: []const u8, bytes: []const u8) !void {
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    try atomicWriteFile(io, path, bytes);
}

fn testMakeTinyModel(allocator: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    try testEnsureDir(io, allocator, dir);
    const cfg_path = try pathJoin(allocator, dir, "config.json");
    defer allocator.free(cfg_path);
    try testWriteFile(io, cfg_path, "{\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3ForCausalLM\"],\"num_hidden_layers\":2,\"hidden_size\":128}");
    const vals = try allocator.alloc(f64, 16 * 128);
    defer allocator.free(vals);
    @memset(vals, 1.0);
    const bytes = try testBuildSafetensors(allocator, &.{
        .{ .name = "model.layers.0.self_attn.q_proj.weight", .dtype = .f16, .shape = &.{ 16, 128 }, .values = vals },
    });
    defer allocator.free(bytes);
    const st_path = try pathJoin(allocator, dir, "model.safetensors");
    defer allocator.free(st_path);
    try testWriteFile(io, st_path, bytes);
}

test "resolve config validates settings and missing model and calibration inputs" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const model_dir = try pathJoin(alloc, root, "model");
    defer alloc.free(model_dir);
    try testMakeTinyModel(alloc, io, model_dir);
    const dst = try pathJoin(alloc, root, "out");
    defer alloc.free(dst);
    const missing = try pathJoin(alloc, root, "missing_calib.txt");
    defer alloc.free(missing);

    // Valid non-production config plans cleanly.
    {
        var rc = try RunConfig.init(alloc, model_dir, dst);
        defer rc.deinit();
        rc.allow_nonproduction = true;
        var resolved = try resolveConfig(alloc, io, &rc, .{});
        defer resolved.deinit();
        try std.testing.expectEqual(@as(u64, 1), resolved.input_facts.eligible_tensors);
        try std.testing.expectEqual(@as(u64, 2048), resolved.input_facts.total_weights);
        try std.testing.expectEqual(@as(?i64, 2), resolved.checkpoint_info.layers);
        try std.testing.expect(!resolved.checkpoint_info.is_moe);
        const sel = resolveExecutionMode(&resolved.config, &resolved.checkpoint_info, resolved.input_facts);
        try std.testing.expectEqualStrings("in_memory", sel.mode);
        try std.testing.expectEqualStrings("per-expert", sel.moe_layout);
        try std.testing.expectEqual(@as(u8, 38), (try selectV6CodePlan(3.5)).low_id);
    }
    // Plan output shape and defaults.
    {
        var rc = try RunConfig.init(alloc, model_dir, dst);
        defer rc.deinit();
        rc.allow_nonproduction = true;
        var plan = try planRun(alloc, io, &rc, .{});
        defer plan.deinit(alloc);
        try std.testing.expectEqualStrings("plan", plan.getString("mode").?);
        try std.testing.expectEqualStrings("in_memory", plan.getString("execution_mode").?);
        try std.testing.expectEqualStrings("nearest", plan.getString("rounding").?);
        const bits = plan.get("bits").?;
        try std.testing.expectEqual(@as(usize, 1), bits.array.len);
        try std.testing.expectEqual(@as(i64, 38), bits.array[0].asInteger().?);
        try std.testing.expectEqual(@as(i64, 2), plan.getInteger("layers").?);
        try std.testing.expectEqual(@as(i64, 0), plan.getInteger("min_calib_tokens").?);
        const phases = plan.get("phases").?;
        try std.testing.expectEqual(@as(usize, 4), phases.array.len);
        try std.testing.expectEqualStrings("verify", phases.array[3].asString().?);
    }
    {
        var rc = try RunConfig.init(alloc, model_dir, dst);
        defer rc.deinit();
        rc.allow_nonproduction = true;
        rc.target_bpw = 2.8;
        var plan = try planRun(alloc, io, &rc, .{});
        defer plan.deinit(alloc);
        try std.testing.expectEqualStrings("u24_tri_f1_k2p75_d4", plan.getString("low_code").?);
        try std.testing.expectEqualStrings("u24_tri_f1_k3_d3", plan.getString("high_code").?);
        try std.testing.expectApproxEqAbs(@as(f64, 0.2), plan.get("high_frac").?.asFloat().?, 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 2.8), plan.get("target_bpw").?.asFloat().?, 1e-12);
        const bits = plan.get("bits").?;
        try std.testing.expectEqual(@as(usize, 2), bits.array.len);
        try std.testing.expectEqual(@as(i64, 5), bits.array[0].asInteger().?);
        try std.testing.expectEqual(@as(i64, 6), bits.array[1].asInteger().?);
    }
    {
        var rc = try RunConfig.init(alloc, model_dir, dst);
        defer rc.deinit();
        rc.allow_nonproduction = true;
        rc.bpw_map = "model.layers.0.self_attn.q_proj.weight=4";
        var plan = try planRun(alloc, io, &rc, .{});
        defer plan.deinit(alloc);
        try std.testing.expectEqualStrings("in_memory", plan.getString("execution_mode").?);
    }
    // Invalid settings.
    {
        var rc = try RunConfig.init(alloc, model_dir, dst);
        defer rc.deinit();
        rc.allow_nonproduction = true;
        rc.mode = "bogus";
        try std.testing.expectError(error.InvalidMode, resolveConfig(alloc, io, &rc, .{}));
    }
    {
        var rc = try RunConfig.init(alloc, model_dir, dst);
        defer rc.deinit();
        rc.allow_nonproduction = true;
        rc.format_version = "6.0";
        try std.testing.expectError(error.UnsupportedLegacyFormat, resolveConfig(alloc, io, &rc, .{}));
    }
    {
        var rc = try RunConfig.init(alloc, model_dir, dst);
        defer rc.deinit();
        rc.allow_nonproduction = true;
        rc.target_bpw = 9.0;
        try std.testing.expectError(error.InvalidConfig, resolveConfig(alloc, io, &rc, .{}));
    }
    {
        var rc = try RunConfig.init(alloc, model_dir, dst);
        defer rc.deinit();
        rc.allow_nonproduction = true;
        rc.bits = &[_]u8{ 2, 5 };
        try std.testing.expectError(error.BitsNotAllowed, resolveConfig(alloc, io, &rc, .{}));
    }
    {
        var rc = try RunConfig.init(alloc, model_dir, dst);
        defer rc.deinit();
        try std.testing.expectError(error.NonProductionSettings, resolveConfig(alloc, io, &rc, .{}));
    }
    {
        var rc = try RunConfig.init(alloc, model_dir, dst);
        defer rc.deinit();
        rc.allow_nonproduction = true;
        const calibs = [_][]const u8{missing};
        rc.calib = &calibs;
        try std.testing.expectError(error.CalibrationFileNotFound, resolveConfig(alloc, io, &rc, .{}));
    }
    {
        var rc = try RunConfig.init(alloc, model_dir, dst);
        defer rc.deinit();
        rc.allow_nonproduction = true;
        const eval_path = try pathJoin(alloc, root, "missing_eval.json");
        defer alloc.free(eval_path);
        rc.eval_path = eval_path;
        try std.testing.expectError(error.EvaluationFileNotFound, resolveConfig(alloc, io, &rc, .{}));
    }
    {
        const missing_model = try pathJoin(alloc, root, "no-such-model");
        defer alloc.free(missing_model);
        var rc = try RunConfig.init(alloc, missing_model, dst);
        defer rc.deinit();
        rc.allow_nonproduction = true;
        try std.testing.expectError(error.ModelNotFound, resolveConfig(alloc, io, &rc, .{}));
    }
}

fn testCountSink(ctx: ?*anyopaque, item: *const JsonValue) void {
    _ = item;
    const count: *usize = @ptrCast(@alignCast(ctx.?));
    count.* += 1;
}

test "execute run writes run session lifecycle with completion markers" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const model_dir = try pathJoin(alloc, root, "model");
    defer alloc.free(model_dir);
    try testMakeTinyModel(alloc, io, model_dir);
    const dst = try pathJoin(alloc, root, "out");
    defer alloc.free(dst);

    const Backend = struct {
        fn run(
            _: ?*anyopaque,
            a: std.mem.Allocator,
            _: std.Io,
            _: *const ResolvedConfig,
            _: ?[]const u8,
            _: []const u8,
            _: []const u8,
            progress: ?*Progress,
        ) anyerror!JsonValue {
            if (progress) |p| {
                var item = try p.event(a, "encode", "progress", null);
                item.deinit(a);
            }
            var report = JsonObject.empty;
            try jsonObjectPut(a, &report, "quantized_layers", .{ .integer = 1 });
            try jsonObjectPut(a, &report, "actual_quant_bpw", .{ .float = 3.25 });
            return .{ .object = report };
        }
    };
    var rc = try RunConfig.init(alloc, model_dir, dst);
    defer rc.deinit();
    rc.allow_nonproduction = true;
    var count: usize = 0;
    var progress = Progress.initWithSink(io, testCountSink, &count, true, true);
    var report = try executeRun(alloc, io, &rc, .{ .execute = Backend.run }, &progress, .{});
    defer report.deinit(alloc);
    try std.testing.expectEqual(@as(i64, 1), report.getInteger("quantized_layers").?);
    try std.testing.expect(count > 0);
    const work_path = try std.fmt.allocPrint(alloc, "{s}.work", .{dst});
    defer alloc.free(work_path);
    const run_path = try pathJoin(alloc, work_path, "run.json");
    defer alloc.free(run_path);
    var manifest = try readJsonFile(alloc, io, run_path, 64 * 1024 * 1024);
    defer manifest.deinit(alloc);
    try std.testing.expectEqualStrings("succeeded", manifest.getString("state").?);
    try std.testing.expectEqual(@as(i64, 1), manifest.get("result").?.getInteger("quantized_layers").?);
    const phases = manifest.get("phases").?;
    var saw_run = false;
    var saw_export = false;
    for (phases.array) |ev| {
        const ph = ev.getString("phase") orelse continue;
        if (std.mem.eql(u8, ph, "run")) saw_run = true;
        if (std.mem.eql(u8, ph, "export")) saw_export = true;
    }
    try std.testing.expect(saw_run and saw_export);
    const marker = try pathJoin(alloc, dst, "hi2_run.json");
    defer alloc.free(marker);
    try std.testing.expect(try pathIsFile(io, alloc, marker));
}

test "workspace policy path layout registrations and recipe validation" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const model_dir = try pathJoin(alloc, root, "models");
    defer alloc.free(model_dir);
    const calib_dir = try pathJoin(alloc, root, "corpus");
    defer alloc.free(calib_dir);
    const out_root = try pathJoin(alloc, root, "outputs");
    defer alloc.free(out_root);
    const state_dir = try pathJoin(alloc, root, "state");
    defer alloc.free(state_dir);
    try testMakeTinyModel(alloc, io, model_dir);
    try testEnsureDir(io, alloc, calib_dir);
    try testEnsureDir(io, alloc, out_root);
    const calib_file = try pathJoin(alloc, calib_dir, "calib.txt");
    defer alloc.free(calib_file);
    try testWriteFile(io, calib_file, "hello\n");
    const artifact_file = try pathJoin(alloc, out_root, "artifact.txt");
    defer alloc.free(artifact_file);
    try testWriteFile(io, artifact_file, "artifact\n");
    const pickle_file = try pathJoin(alloc, calib_dir, "bad.pkl");
    defer alloc.free(pickle_file);
    try testWriteFile(io, pickle_file, "pickle");

    var policy = try WorkspacePolicy.init(
        alloc,
        io,
        &[_][]const u8{model_dir},
        &[_][]const u8{calib_dir},
        &[_][]const u8{out_root},
        state_dir,
    );
    defer policy.deinit();
    const st = (try statPath(alloc, io, state_dir, false)).?;
    try std.testing.expectEqual(@as(u32, 0o700), st.mode & 0o777);

    const resolved_model = try policy.resolveModel(alloc, model_dir);
    defer alloc.free(resolved_model);
    try std.testing.expectEqualStrings(model_dir, resolved_model);
    const resolved_calib = try policy.resolveCalibration(alloc, calib_file);
    defer alloc.free(resolved_calib);
    const resolved_artifact = try policy.resolveArtifact(alloc, artifact_file);
    defer alloc.free(resolved_artifact);
    try std.testing.expectEqualStrings(artifact_file, resolved_artifact);
    try std.testing.expectError(error.PathEscape, policy.resolveModel(alloc, calib_dir));
    try std.testing.expectError(error.UntrustedCache, policy.resolveCalibration(alloc, pickle_file));
    try std.testing.expectError(error.InvalidPath, policy.resolveOutput(alloc, artifact_file));
    try std.testing.expectError(error.InputOutputOverlap, policy.resolveOutput(alloc, out_root));
    try std.testing.expectError(error.InvalidPath, policy.resolveCalibration(alloc, "/no/such/calib.txt"));
    try std.testing.expectError(error.UnknownId, policy.resolveModel(alloc, "model:deadbeef"));

    const id1 = try policy.register(alloc, "model", model_dir);
    defer alloc.free(id1);
    try std.testing.expect(std.mem.startsWith(u8, id1, "model:"));
    const id2 = try policy.register(alloc, "model", model_dir);
    defer alloc.free(id2);
    try std.testing.expectEqualStrings(id1, id2);
    const resolved_by_id = try policy.resolveModel(alloc, id1);
    defer alloc.free(resolved_by_id);
    try std.testing.expectEqualStrings(model_dir, resolved_by_id);
    try std.testing.expectError(error.IdKind, policy.resolveOutput(alloc, id1));
    try std.testing.expectError(error.InvalidKind, policy.register(alloc, "other", model_dir));

    const empty_state = try pathJoin(alloc, root, "state_empty");
    defer alloc.free(empty_state);
    var empty_policy = try WorkspacePolicy.init(
        alloc,
        io,
        &[_][]const u8{},
        &[_][]const u8{},
        &[_][]const u8{},
        empty_state,
    );
    defer empty_policy.deinit();
    try std.testing.expectError(error.UnconfiguredRoot, empty_policy.resolveModel(alloc, model_dir));
    const bad_state = try pathJoin(alloc, root, "state_bad_mode");
    defer alloc.free(bad_state);
    try testEnsureDir(io, alloc, bad_state);
    try std.testing.expectError(error.InvalidState, WorkspacePolicy.init(
        alloc,
        io,
        &[_][]const u8{model_dir},
        &[_][]const u8{calib_dir},
        &[_][]const u8{out_root},
        bad_state,
    ));

    const doc_str = try std.fmt.allocPrint(alloc,
        "{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}/run1\",\"calib\":[\"{s}\"],\"allow_nonproduction\":true}}}}",
        .{ model_dir, out_root, calib_file });
    defer alloc.free(doc_str);
    var doc = try parseJson(alloc, doc_str);
    defer doc.deinit(alloc);
    var normalized = try policy.validateRecipe(alloc, &doc);
    defer normalized.deinit(alloc);
    const normalized_cfg = normalized.get("config").?;
    const workdir = normalized_cfg.getString("workdir").?;
    const cache_dir = normalized_cfg.getString("cache_dir").?;
    try std.testing.expect(std.mem.startsWith(u8, workdir, state_dir));
    try std.testing.expect(std.mem.indexOf(u8, workdir, "/work/") != null);
    const expected_cache = try pathJoin(alloc, state_dir, "cache");
    defer alloc.free(expected_cache);
    try std.testing.expectEqualStrings(expected_cache, cache_dir);
    try std.testing.expect(try pathIsDir(io, alloc, workdir));
    try std.testing.expect(try pathIsDir(io, alloc, cache_dir));
    const wst = (try statPath(alloc, io, workdir, false)).?;
    try std.testing.expectEqual(@as(u32, 0o700), wst.mode & 0o777);

    var norm_doc_obj = JsonObject.empty;
    try jsonObjectPut(alloc, &norm_doc_obj, "schema_version", .{ .integer = 1 });
    var norm_cfg_obj = JsonObject.empty;
    var nit = normalized_cfg.object.iterator();
    while (nit.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "trust_remote_code")) continue;
        var cloned = try cloneJson(alloc, entry.value_ptr);
        errdefer cloned.deinit(alloc);
        try jsonObjectPut(alloc, &norm_cfg_obj, entry.key_ptr.*, cloned);
    }
    try jsonObjectPut(alloc, &norm_doc_obj, "config", .{ .object = norm_cfg_obj });
    var norm_doc = JsonValue{ .object = norm_doc_obj };
    defer norm_doc.deinit(alloc);
    var normalized2 = try policy.validateRecipe(alloc, &norm_doc);
    defer normalized2.deinit(alloc);
    try std.testing.expectEqualStrings(
        normalized_cfg.getString("workdir").?,
        normalized2.get("config").?.getString("workdir").?,
    );

    var bad_doc = try parseJson(alloc, "{\"schema_version\":1,\"config\":{\"src\":\"/x\",\"dst\":\"/y\",\"trust_remote_code\":true}}");
    defer bad_doc.deinit(alloc);
    try std.testing.expectError(error.ForbiddenField, policy.validateRecipe(alloc, &bad_doc));
    const bad_type_str = try std.fmt.allocPrint(alloc,
        "{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}/run_bad\",\"calib\":[\"{s}\"],\"seq_len\":\"bad\"}}}}",
        .{ model_dir, out_root, calib_file });
    defer alloc.free(bad_type_str);
    var bad_type = try parseJson(alloc, bad_type_str);
    defer bad_type.deinit(alloc);
    try std.testing.expectError(error.InvalidRecipe, policy.validateRecipe(alloc, &bad_type));
}

fn testSuccessDispatch(
    _: ?*anyopaque,
    allocator: std.mem.Allocator,
    _: std.Io,
    _: *JobStore,
    _: []const u8,
    _: []const u8,
    _: *const JsonValue,
    _: *Progress,
) anyerror!JsonValue {
    var result = JsonObject.empty;
    try jsonObjectPut(allocator, &result, "ok", .{ .boolean = true });
    return .{ .object = result };
}

test "job store persists state transitions cancellation leases and recovery" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const jobs_root = try pathJoin(alloc, root, "jobs");
    defer alloc.free(jobs_root);
    const target = try pathJoin(alloc, root, "input.txt");
    defer alloc.free(target);
    try testWriteFile(io, target, "data");
    var store = try JobStore.init(alloc, io, jobs_root);
    defer store.deinit();

    const req_str = try std.fmt.allocPrint(alloc, "{{\"path\":\"{s}\"}}", .{target});
    defer alloc.free(req_str);
    var req = try parseJson(alloc, req_str);
    defer req.deinit(alloc);

    var submitted = try store.submit(alloc, "validate", &req, "key-1");
    defer submitted.deinit(alloc);
    const job_id = try alloc.dupe(u8, submitted.getString("job_id").?);
    defer alloc.free(job_id);
    try validateJobId(job_id);
    try std.testing.expectEqualStrings("queued", submitted.getString("state").?);
    try std.testing.expectEqualStrings("validate", submitted.getString("operation").?);
    const ev0 = submitted.get("events").?.array;
    try std.testing.expect(ev0.len >= 1);
    try std.testing.expectEqualStrings("queued", ev0[0].getString("status").?);

    // Exact idempotent retry returns the same job; different request conflicts.
    var dup = try store.submit(alloc, "validate", &req, "key-1");
    defer dup.deinit(alloc);
    try std.testing.expectEqualStrings(job_id, dup.getString("job_id").?);
    const other_req_str = try std.fmt.allocPrint(alloc, "{{\"path\":\"{s}/other\"}}", .{root});
    defer alloc.free(other_req_str);
    var other_req = try parseJson(alloc, other_req_str);
    defer other_req.deinit(alloc);
    try std.testing.expectError(error.IdempotencyConflict, store.submit(alloc, "validate", &other_req, "key-1"));

    // Successful worker lifecycle: running event, progress receipt, terminal success.
    const code = try superviseJob(&store, alloc, io, job_id, .{ .dispatch = testSuccessDispatch }, .{});
    try std.testing.expectEqual(@as(i64, 0), code);
    var done = try store.status(alloc, job_id, 0, MAX_STATUS_EVENTS);
    defer done.deinit(alloc);
    try std.testing.expectEqualStrings("succeeded", done.getString("state").?);
    try std.testing.expectEqual(@as(i64, 0), done.getInteger("returncode").?);
    try std.testing.expect(done.get("result").?.getBool("ok").?);
    const ownership = done.get("ownership").?;
    try std.testing.expect(!ownership.getBool("supervisor").?);
    try std.testing.expect(!ownership.getBool("worker").?);
    var saw_running = false;
    var saw_worker_started = false;
    var saw_succeeded = false;
    for (done.get("events").?.array) |ev| {
        const phase = ev.getString("phase") orelse continue;
        const status = ev.getString("status") orelse continue;
        if (std.mem.eql(u8, phase, "job") and std.mem.eql(u8, status, "running")) saw_running = true;
        if (std.mem.eql(u8, phase, "worker") and std.mem.eql(u8, status, "started")) saw_worker_started = true;
        if (std.mem.eql(u8, phase, "job") and std.mem.eql(u8, status, "succeeded")) saw_succeeded = true;
    }
    try std.testing.expect(saw_running and saw_worker_started and saw_succeeded);
    var cancel_done = try store.cancel(alloc, job_id);
    defer cancel_done.deinit(alloc);
    try std.testing.expectEqualStrings("already_finished", cancel_done.getString("cancellation").?);

    // Pagination returns bounded pages with cursors.
    var page = try store.status(alloc, job_id, 1, 1);
    defer page.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 1), page.get("events").?.array.len);
    try std.testing.expect(page.getInteger("next_cursor").? > 1);

    // Queued cancellation transitions directly to cancelled.
    var q_id_val = try store.submit(alloc, "validate", &req, "key-cancel");
    defer q_id_val.deinit(alloc);
    const q_id = try alloc.dupe(u8, q_id_val.getString("job_id").?);
    defer alloc.free(q_id);
    var q_cancel = try store.cancel(alloc, q_id);
    defer q_cancel.deinit(alloc);
    try std.testing.expectEqualStrings("cancelled", q_cancel.getString("state").?);
    try std.testing.expectEqualStrings("cancelled", q_cancel.getString("cancellation").?);

    // Failing dispatcher records failure and releases leases.
    const FailDispatch = struct {
        fn run(_: ?*anyopaque, _: std.mem.Allocator, _: std.Io, _: *JobStore, _: []const u8, _: []const u8, _: *const JsonValue, _: *Progress) anyerror!JsonValue {
            return error.TestFailure;
        }
    };
    var f_id_val = try store.submit(alloc, "validate", &req, "key-fail");
    defer f_id_val.deinit(alloc);
    const f_id = try alloc.dupe(u8, f_id_val.getString("job_id").?);
    defer alloc.free(f_id);
    _ = try superviseJob(&store, alloc, io, f_id, .{ .dispatch = FailDispatch.run }, .{});
    var failed = try store.status(alloc, f_id, 0, MAX_STATUS_EVENTS);
    defer failed.deinit(alloc);
    try std.testing.expectEqualStrings("failed", failed.getString("state").?);
    try std.testing.expectEqualStrings("TestFailure", failed.get("error").?.getString("type").?);

    // Conflicting path jobs queue until the holder releases its lease.
    const ConflictCtx = struct {
        store: *JobStore,
        alloc: std.mem.Allocator,
        io: std.Io,
        waiting_id: []const u8,
        saw_queued: bool = false,
        saw_ownership: bool = false,
    };
    const BlockingDispatch = struct {
        fn run(
            ctx_opt: ?*anyopaque,
            allocator: std.mem.Allocator,
            io_arg: std.Io,
            store_arg: *JobStore,
            target_job: []const u8,
            _: []const u8,
            _: *const JsonValue,
            progress: *Progress,
        ) anyerror!JsonValue {
            const ctx: *ConflictCtx = @ptrCast(@alignCast(ctx_opt.?));
            var during = try store_arg.status(allocator, target_job, 0, MAX_STATUS_EVENTS);
            defer during.deinit(allocator);
            if (std.mem.eql(u8, during.getString("state").?, "running") and
                during.get("ownership").?.getBool("supervisor").? and
                during.get("ownership").?.getBool("worker").?)
            {
                ctx.saw_ownership = true;
            }
            _ = try superviseJob(store_arg, allocator, io_arg, ctx.waiting_id, .{ .dispatch = testSuccessDispatch }, .{});
            var waiting = try store_arg.status(allocator, ctx.waiting_id, 0, MAX_STATUS_EVENTS);
            defer waiting.deinit(allocator);
            if (std.mem.eql(u8, waiting.getString("state").?, "queued")) ctx.saw_queued = true;
            var item = try progress.event(allocator, "dispatch", "done", null);
            item.deinit(allocator);
            var result = JsonObject.empty;
            try jsonObjectPut(allocator, &result, "holder", .{ .boolean = true });
            return .{ .object = result };
        }
    };
    var h1_val = try store.submit(alloc, "validate", &req, "hold");
    defer h1_val.deinit(alloc);
    const h1_id = try alloc.dupe(u8, h1_val.getString("job_id").?);
    defer alloc.free(h1_id);
    var h2_val = try store.submit(alloc, "validate", &req, "wait");
    defer h2_val.deinit(alloc);
    const h2_id = try alloc.dupe(u8, h2_val.getString("job_id").?);
    defer alloc.free(h2_id);
    var conflict_ctx = ConflictCtx{ .store = &store, .alloc = alloc, .io = io, .waiting_id = h2_id };
    _ = try superviseJob(&store, alloc, io, h1_id, .{ .context = &conflict_ctx, .dispatch = BlockingDispatch.run }, .{});
    try std.testing.expect(conflict_ctx.saw_ownership);
    try std.testing.expect(conflict_ctx.saw_queued);
    _ = try superviseJob(&store, alloc, io, h2_id, .{ .dispatch = testSuccessDispatch }, .{});
    var h2_done = try store.status(alloc, h2_id, 0, MAX_STATUS_EVENTS);
    defer h2_done.deinit(alloc);
    try std.testing.expectEqualStrings("succeeded", h2_done.getString("state").?);

    // Running cancellation and cooperative worker interruption.
    const CancelCtx = struct {
        saw_cancelling: bool = false,
    };
    const CancellingDispatch = struct {
        fn run(
            ctx_opt: ?*anyopaque,
            allocator: std.mem.Allocator,
            _: std.Io,
            store_arg: *JobStore,
            target_job: []const u8,
            _: []const u8,
            _: *const JsonValue,
            progress: *Progress,
        ) anyerror!JsonValue {
            const ctx: *CancelCtx = @ptrCast(@alignCast(ctx_opt.?));
            var ack = try store_arg.cancel(allocator, target_job);
            defer ack.deinit(allocator);
            if (std.mem.eql(u8, ack.getString("state").?, "cancelling") and std.mem.eql(u8, ack.getString("cancellation").?, "requested")) {
                ctx.saw_cancelling = true;
            }
            var item = try progress.event(allocator, "dispatch", "step", null);
            item.deinit(allocator);
            var result = JsonObject.empty;
            try jsonObjectPut(allocator, &result, "ignored", .{ .boolean = true });
            return .{ .object = result };
        }
    };
    var r_id_val = try store.submit(alloc, "validate", &req, "run-cancel");
    defer r_id_val.deinit(alloc);
    const r_id = try alloc.dupe(u8, r_id_val.getString("job_id").?);
    defer alloc.free(r_id);
    var cancel_ctx = CancelCtx{};
    _ = try superviseJob(&store, alloc, io, r_id, .{ .context = &cancel_ctx, .dispatch = CancellingDispatch.run }, .{});
    try std.testing.expect(cancel_ctx.saw_cancelling);
    var r_done = try store.status(alloc, r_id, 0, MAX_STATUS_EVENTS);
    defer r_done.deinit(alloc);
    try std.testing.expectEqualStrings("cancelled", r_done.getString("state").?);
    try std.testing.expectEqualStrings("Cancelled", r_done.get("error").?.getString("type").?);
}

test "job progress bounds oversized event payloads" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const jobs_root = try pathJoin(alloc, root, "jobs");
    defer alloc.free(jobs_root);
    const target = try pathJoin(alloc, root, "input.txt");
    defer alloc.free(target);
    try testWriteFile(io, target, "data");
    var store = try JobStore.init(alloc, io, jobs_root);
    defer store.deinit();
    const req_str = try std.fmt.allocPrint(alloc, "{{\"path\":\"{s}\"}}", .{target});
    defer alloc.free(req_str);
    var req = try parseJson(alloc, req_str);
    defer req.deinit(alloc);
    const BigDispatch = struct {
        fn run(
            _: ?*anyopaque,
            allocator: std.mem.Allocator,
            _: std.Io,
            _: *JobStore,
            _: []const u8,
            _: []const u8,
            _: *const JsonValue,
            progress: *Progress,
        ) anyerror!JsonValue {
            const big = try allocator.alloc(u8, 20_000);
            defer allocator.free(big);
            @memset(big, 'x');
            var details = JsonObject.empty;
            defer {
                var tmp_val = JsonValue{ .object = details };
                tmp_val.deinit(allocator);
            }
            try jsonObjectPutString(allocator, &details, "message", big);
            var item = try progress.event(allocator, "custom", "big", &details);
            item.deinit(allocator);
            var result = JsonObject.empty;
            try jsonObjectPut(allocator, &result, "ok", .{ .boolean = true });
            return .{ .object = result };
        }
    };
    var submitted = try store.submit(alloc, "validate", &req, "key-big");
    defer submitted.deinit(alloc);
    const job_id = try alloc.dupe(u8, submitted.getString("job_id").?);
    defer alloc.free(job_id);
    _ = try superviseJob(&store, alloc, io, job_id, .{ .dispatch = BigDispatch.run }, .{});
    var done = try store.status(alloc, job_id, 0, MAX_STATUS_EVENTS);
    defer done.deinit(alloc);
    try std.testing.expectEqualStrings("succeeded", done.getString("state").?);
    var found = false;
    for (done.get("events").?.array) |ev| {
        if (std.mem.eql(u8, ev.getString("phase") orelse "", "log") and
            std.mem.eql(u8, ev.getString("status") orelse "", "message"))
        {
            try std.testing.expect(ev.getBool("truncated").?);
            try std.testing.expect(ev.getString("message").?.len <= MAX_EVENT_BYTES / 8);
            found = true;
        }
    }
    try std.testing.expect(found);
}

fn testQuantOutField(fields: []const QuantOutTensor, suffix: []const u8) ?QuantOutTensor {
    for (fields) |field| {
        if (std.mem.endsWith(u8, field.name, suffix)) return field;
    }
    return null;
}

fn testQuantAligned(comptime T: type, bytes: []const u8) []const T {
    const aligned: []align(@alignOf(T)) const u8 = @alignCast(bytes);
    return std.mem.bytesAsSlice(T, aligned);
}

fn testQuantToyValues(allocator: std.mem.Allocator, rows: usize, cols: usize) ![]f64 {
    const vals = try allocator.alloc(f64, rows * cols);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const i = r * cols + c;
            const base = (@as(f64, @floatFromInt((i * 37) % 113)) - 56.0) / 23.0;
            const wave = @sin(@as(f64, @floatFromInt(i)) * 0.071 + @as(f64, @floatFromInt(r)) * 0.3) * 0.55;
            vals[i] = base + wave;
        }
    }
    return vals;
}

fn testQuantUnrotateRow(row: []f32) void {
    var base: usize = 0;
    while (base < row.len) : (base += 128) {
        var tmp: [128]f64 = undefined;
        for (0..128) |i| tmp[i] = @floatCast(row[base + i]);
        quantFwht128Inplace(&tmp);
        for (0..128) |i| {
            const sign: f64 = @floatCast(quantColSign(QUANT_COL_SEED, @intCast(base + i)));
            row[base + i] = @floatCast(tmp[i] * sign);
        }
    }
}

fn testWriteQuantToyModel(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    vals: []const f64,
    rows: usize,
    cols: usize,
) !void {
    try testEnsureDir(io, allocator, dir);
    const cfg_path = try pathJoin(allocator, dir, "config.json");
    defer allocator.free(cfg_path);
    try testWriteFile(
        io,
        cfg_path,
        "{\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3ForCausalLM\"],\"num_hidden_layers\":1,\"hidden_size\":128}",
    );
    const bytes = try testBuildSafetensors(allocator, &.{
        .{
            .name = "model.layers.0.self_attn.q_proj.weight",
            .dtype = .f32,
            .shape = &.{ rows, cols },
            .values = vals,
        },
    });
    defer allocator.free(bytes);
    const st_path = try pathJoin(allocator, dir, "model.safetensors");
    defer allocator.free(st_path);
    try testWriteFile(io, st_path, bytes);
}

test "quant v6.2 weight QAD refines encoded scales without changing bitstream" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const rows: usize = 16;
    const cols: usize = 256;
    const blk_k: usize = 128;
    const codec = quantSelectCodec(3.5);
    const vals = try testQuantToyValues(alloc, rows, cols);
    defer alloc.free(vals);
    const bytes = try testBuildSafetensors(alloc, &.{
        .{
            .name = "model.layers.0.self_attn.q_proj.weight",
            .dtype = .f32,
            .shape = &.{ rows, cols },
            .values = vals,
        },
    });
    defer alloc.free(bytes);
    var sf = try SafetensorsFile.openBytes(alloc, io, bytes);
    defer sf.deinit();

    var arena_off = std.heap.ArenaAllocator.init(alloc);
    defer arena_off.deinit();
    var fields_off = std.ArrayList(QuantOutTensor).empty;
    defer fields_off.deinit(arena_off.allocator());
    const stats_off = try quantEncodeTensor(
        alloc,
        arena_off.allocator(),
        &fields_off,
        &sf,
        "model.layers.0.self_attn.q_proj.weight",
        codec,
        blk_k,
        false,
    );
    try std.testing.expect(!stats_off.qad_ran);
    try std.testing.expect(stats_off.qad_sqnr_delta_db == null);

    var arena_on = std.heap.ArenaAllocator.init(alloc);
    defer arena_on.deinit();
    var fields_on = std.ArrayList(QuantOutTensor).empty;
    defer fields_on.deinit(arena_on.allocator());
    const stats_on = try quantEncodeTensor(
        alloc,
        arena_on.allocator(),
        &fields_on,
        &sf,
        "model.layers.0.self_attn.q_proj.weight",
        codec,
        blk_k,
        true,
    );
    try std.testing.expect(stats_on.qad_ran);
    try std.testing.expectEqualStrings("weight_mse", stats_on.qad_objective.?);
    try std.testing.expect(stats_on.qad_sqnr_delta_db != null);
    try std.testing.expect(stats_on.qad_sqnr_delta_db.? >= 0.0);
    try std.testing.expect(stats_on.qad_sqnr_after_db.? >= stats_on.qad_sqnr_before_db.? - 1e-9);
    try std.testing.expectEqual(stats_off.bytes, stats_on.bytes);

    const off_codes_f = testQuantOutField(fields_off.items, ".hi2v6_codes").?;
    const off_off_f = testQuantOutField(fields_off.items, ".hi2v6_tile_off").?;
    const off_ids_f = testQuantOutField(fields_off.items, ".hi2v6_tile_code_id").?;
    const off_scale_f = testQuantOutField(fields_off.items, ".hi2v6_row_scale").?;
    const off_blk_f = testQuantOutField(fields_off.items, ".hi2v6_blk_scale").?;
    const on_codes_f = testQuantOutField(fields_on.items, ".hi2v6_codes").?;
    const on_off_f = testQuantOutField(fields_on.items, ".hi2v6_tile_off").?;
    const on_ids_f = testQuantOutField(fields_on.items, ".hi2v6_tile_code_id").?;
    const on_scale_f = testQuantOutField(fields_on.items, ".hi2v6_row_scale").?;
    const on_blk_f = testQuantOutField(fields_on.items, ".hi2v6_blk_scale").?;

    // QAD only refines scales: codes/tile layout remain bit-identical.
    try std.testing.expectEqualSlices(u8, off_codes_f.data, on_codes_f.data);
    try std.testing.expectEqualSlices(u8, off_off_f.data, on_off_f.data);
    try std.testing.expectEqualSlices(u8, off_ids_f.data, on_ids_f.data);

    const codes_on = testQuantAligned(u32, on_codes_f.data);
    const off_on = testQuantAligned(u32, on_off_f.data);
    const ids_on = testQuantAligned(u8, on_ids_f.data);
    const scales_off = testQuantAligned(f32, off_scale_f.data);
    const scales_on = testQuantAligned(f32, on_scale_f.data);
    const blk_off = testQuantAligned(f16, off_blk_f.data);
    const blk_on = testQuantAligned(f16, on_blk_f.data);
    try std.testing.expectEqual(rows, scales_on.len);
    try std.testing.expectEqual(rows * (cols / blk_k), blk_on.len);

    // Disabled QAD must match the legacy RMS/sigma and block-ratio scales bit for bit.
    const row_buf = try alloc.alloc(f32, cols);
    defer alloc.free(row_buf);
    const n_blk = cols / blk_k;
    var saw_scale_diff = false;
    for (0..rows) |r| {
        for (0..cols) |c| row_buf[c] = @floatCast(vals[r * cols + c]);
        try quantRotateRow(row_buf);
        const rms = quantRowRms(row_buf);
        const sigma: f32 = codec.sigma_c;
        const expected_scale: f32 = if (rms > 0.0 and sigma > 0.0) rms / sigma else 1.0;
        try std.testing.expectEqual(expected_scale, scales_off[r]);
        try std.testing.expect(std.math.isFinite(scales_on[r]) and scales_on[r] > 0.0);
        if (scales_on[r] != scales_off[r]) saw_scale_diff = true;
        for (0..n_blk) |b| {
            const lo = b * blk_k;
            const hi = lo + blk_k;
            const brms = quantRowRms(row_buf[lo..hi]);
            const rel: f32 = if (rms == 0.0 or brms == 0.0) 1.0 else brms / rms;
            const expected_rel: f16 = @floatCast(rel);
            try std.testing.expectEqual(expected_rel, blk_off[r * n_blk + b]);
            const refined_rel: f32 = @floatCast(blk_on[r * n_blk + b]);
            try std.testing.expect(std.math.isFinite(refined_rel) and refined_rel > 0.0);
        }
    }
    try std.testing.expect(saw_scale_diff);

    // Decode the refined bitstream and verify finite original-domain round-trip.
    const q = try alloc.alloc(i8, rows * cols);
    defer alloc.free(q);
    try codecs_extra.decodeTiles(
        codecs_extra.Words.init(codes_on),
        off_on,
        ids_on,
        @intCast(rows),
        @intCast(cols),
        .{ .strict = true },
        q,
    );
    const recon = try alloc.alloc(f32, rows * cols);
    defer alloc.free(recon);
    var after_sumsq: f64 = 0.0;
    var after_sumerr: f64 = 0.0;
    for (0..rows) |r| {
        for (0..cols) |c| row_buf[c] = @floatCast(vals[r * cols + c]);
        try quantRotateRow(row_buf);
        for (0..cols) |c| {
            const b = c / blk_k;
            const rel: f32 = @floatCast(blk_on[r * n_blk + b]);
            const eff = scales_on[r] * rel;
            const qv: f64 = @floatFromInt(q[r * cols + c]);
            const x: f64 = @floatCast(row_buf[c]);
            const y: f64 = qv * @as(f64, eff);
            after_sumsq += x * x;
            const d = y - x;
            after_sumerr += d * d;
            recon[r * cols + c] = @floatCast(y);
        }
        testQuantUnrotateRow(recon[r * cols ..][0..cols]);
    }
    try std.testing.expect(after_sumerr <= stats_off.sumerr * (1.0 + 1e-9));
    const after_sqnr = quantSqnrDb(after_sumsq, after_sumerr).?;
    const before_sqnr = quantSqnrDb(stats_off.sumsq, stats_off.sumerr).?;
    try std.testing.expect(after_sqnr >= before_sqnr - 1e-6);
    var orig_sumsq: f64 = 0.0;
    var orig_sumerr: f64 = 0.0;
    for (0..rows * cols) |i| {
        const y = recon[i];
        try std.testing.expect(std.math.isFinite(y));
        const x: f64 = @floatCast(@as(f32, @floatCast(vals[i])));
        const y64: f64 = @floatCast(y);
        orig_sumsq += x * x;
        const d = y64 - x;
        orig_sumerr += d * d;
    }
    const orig_sqnr = quantSqnrDb(orig_sumsq, orig_sumerr).?;
    try std.testing.expect(orig_sqnr >= before_sqnr - 0.01);
}

test "quantizeRunBackend reports weight QAD metadata and preserves bpw" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const model_dir = try pathJoin(alloc, root, "model");
    defer alloc.free(model_dir);
    const rows: usize = 16;
    const cols: usize = 256;
    const vals = try testQuantToyValues(alloc, rows, cols);
    defer alloc.free(vals);
    try testWriteQuantToyModel(alloc, io, model_dir, vals, rows, cols);
    const dst_off = try pathJoin(alloc, root, "out_off");
    defer alloc.free(dst_off);
    const dst_on = try pathJoin(alloc, root, "out_on");
    defer alloc.free(dst_on);

    var rc_off = try RunConfig.init(alloc, model_dir, dst_off);
    defer rc_off.deinit();
    rc_off.allow_nonproduction = true;
    rc_off.target_bpw = 3.5;
    rc_off.qad = false;
    rc_off.verify = false;
    var report_off = try executeRun(alloc, io, &rc_off, quantizeRunBackend(), null, .{});
    defer report_off.deinit(alloc);

    var rc_on = try RunConfig.init(alloc, model_dir, dst_on);
    defer rc_on.deinit();
    rc_on.allow_nonproduction = true;
    rc_on.target_bpw = 3.5;
    rc_on.qad = true;
    rc_on.verify = false;
    var report_on = try executeRun(alloc, io, &rc_on, quantizeRunBackend(), null, .{});
    defer report_on.deinit(alloc);

    try std.testing.expectEqual(false, report_off.get("qad").?.asBool().?);
    try std.testing.expect(report_off.get("qad_objective") == null);
    try std.testing.expect(report_off.get("qad_sqnr_delta_db") == null);
    try std.testing.expectEqual(true, report_on.get("qad").?.asBool().?);
    try std.testing.expectEqualStrings("weight_mse", report_on.getString("qad_objective").?);
    const delta = report_on.getFloat("qad_sqnr_delta_db").?;
    try std.testing.expect(std.math.isFinite(delta));
    try std.testing.expect(delta >= 0.0);
    try std.testing.expect(report_on.getFloat("qad_sqnr_after_db").? >= report_on.getFloat("qad_sqnr_before_db").? - 1e-9);
    try std.testing.expect(report_on.getFloat("sqnr_db").? >= report_off.getFloat("sqnr_db").? - 1e-9);
    try std.testing.expectApproxEqAbs(report_on.getFloat("actual_quant_bpw").?, report_off.getFloat("actual_quant_bpw").?, 1e-12);
    try std.testing.expectEqual(@as(i64, 1), report_on.getInteger("quantized_layers").?);

    const off_tensor = &report_off.get("tensors").?.array[0];
    const on_tensor = &report_on.get("tensors").?.array[0];
    try std.testing.expect(off_tensor.get("qad") == null);
    try std.testing.expectEqual(true, on_tensor.get("qad").?.asBool().?);
    try std.testing.expectEqualStrings("weight_mse", on_tensor.getString("qad_objective").?);
    try std.testing.expect(on_tensor.getFloat("qad_sqnr_delta_db").? >= 0.0);

    for ([_][]const u8{ dst_off, dst_on }, [_]bool{ false, true }) |dst, want_qad| {
        const report_path = try pathJoin(alloc, dst, "hi2v6_report.json");
        defer alloc.free(report_path);
        var disk_report = try readJsonFile(alloc, io, report_path, 16 * 1024 * 1024);
        defer disk_report.deinit(alloc);
        try std.testing.expectEqual(want_qad, disk_report.get("qad").?.asBool().?);
        const cfg_path = try pathJoin(alloc, dst, "config.json");
        defer alloc.free(cfg_path);
        var out_cfg = try readJsonFile(alloc, io, cfg_path, 16 * 1024 * 1024);
        defer out_cfg.deinit(alloc);
        try std.testing.expectEqual(want_qad, out_cfg.get("quantization_config").?.get("qad").?.asBool().?);
    }

    const path_off = try pathJoin(alloc, dst_off, "model.safetensors");
    defer alloc.free(path_off);
    const path_on = try pathJoin(alloc, dst_on, "model.safetensors");
    defer alloc.free(path_on);
    var sf_off = try SafetensorsFile.open(alloc, io, path_off);
    defer sf_off.deinit();
    var sf_on = try SafetensorsFile.open(alloc, io, path_on);
    defer sf_on.deinit();

    for ([_][]const u8{
        "model.layers.0.self_attn.q_proj.hi2v6_codes",
        "model.layers.0.self_attn.q_proj.hi2v6_tile_off",
        "model.layers.0.self_attn.q_proj.hi2v6_tile_code_id",
    }) |field_name| {
        var t_off = try sf_off.loadTensor(alloc, field_name);
        defer t_off.deinit();
        var t_on = try sf_on.loadTensor(alloc, field_name);
        defer t_on.deinit();
        try std.testing.expectEqualSlices(u8, t_off.data, t_on.data);
    }

    var scale_off_t = try sf_off.loadTensor(alloc, "model.layers.0.self_attn.q_proj.hi2v6_row_scale");
    defer scale_off_t.deinit();
    var scale_on_t = try sf_on.loadTensor(alloc, "model.layers.0.self_attn.q_proj.hi2v6_row_scale");
    defer scale_on_t.deinit();
    const out_scales_off = testQuantAligned(f32, scale_off_t.data);
    const out_scales_on = testQuantAligned(f32, scale_on_t.data);
    try std.testing.expectEqual(rows, out_scales_on.len);
    var saw_refined = false;
    for (out_scales_off, out_scales_on) |s_off, s_on| {
        try std.testing.expect(std.math.isFinite(s_off) and s_off > 0.0);
        try std.testing.expect(std.math.isFinite(s_on) and s_on > 0.0);
        if (s_on != s_off) saw_refined = true;
    }
    try std.testing.expect(saw_refined);

    var blk_on_t = try sf_on.loadTensor(alloc, "model.layers.0.self_attn.q_proj.hi2v6_blk_scale");
    defer blk_on_t.deinit();
    const out_blk_on = testQuantAligned(f16, blk_on_t.data);
    for (out_blk_on) |rel_h| {
        const rel: f32 = @floatCast(rel_h);
        try std.testing.expect(std.math.isFinite(rel) and rel > 0.0);
    }

    // Decode the QAD output through the shared codec decoder; reconstructed
    // weights must be finite.
    var codes_t = try sf_on.loadTensor(alloc, "model.layers.0.self_attn.q_proj.hi2v6_codes");
    defer codes_t.deinit();
    var off_t = try sf_on.loadTensor(alloc, "model.layers.0.self_attn.q_proj.hi2v6_tile_off");
    defer off_t.deinit();
    var ids_t = try sf_on.loadTensor(alloc, "model.layers.0.self_attn.q_proj.hi2v6_tile_code_id");
    defer ids_t.deinit();
    const out_codes = testQuantAligned(u32, codes_t.data);
    const out_off = testQuantAligned(u32, off_t.data);
    const out_ids = testQuantAligned(u8, ids_t.data);
    const q = try alloc.alloc(i8, rows * cols);
    defer alloc.free(q);
    try codecs_extra.decodeTiles(
        codecs_extra.Words.init(out_codes),
        out_off,
        out_ids,
        @intCast(rows),
        @intCast(cols),
        .{ .strict = true },
        q,
    );
    const n_blk = cols / 128;
    for (0..rows) |r| {
        for (0..cols) |c| {
            const rel: f32 = @floatCast(out_blk_on[r * n_blk + c / 128]);
            const w: f64 = @as(f64, @floatFromInt(q[r * cols + c])) * @as(f64, out_scales_on[r] * rel);
            try std.testing.expect(std.math.isFinite(w));
        }
    }
}

fn testFixtureAddF32(
    a: std.mem.Allocator,
    fields: *std.ArrayList(sw.Field),
    name: []const u8,
    shape: []const usize,
    seed: usize,
    ones: bool,
) !void {
    var n: usize = 1;
    for (shape) |d| n = try std.math.mul(usize, n, d);
    const data = try a.alloc(f32, n);
    for (data, 0..) |*v, i| {
        if (ones) {
            v.* = 1.0;
        } else {
            const raw: i64 = @intCast((i * 17 + seed * 13 + 3) % 31);
            v.* = @as(f32, @floatFromInt(raw - 15)) / 24.0;
        }
    }
    try fields.append(a, .{
        .name = try a.dupe(u8, name),
        .dtype = "F32",
        .shape = try a.dupe(usize, shape),
        .data = std.mem.sliceAsBytes(data),
    });
}

fn testFixtureByteCodepoint(byte: u8) u21 {
    var next_extra: u21 = 256;
    for (0..256) |b| {
        const direct = (b >= '!' and b <= '~') or
            (b >= 0xA1 and b <= 0xAC) or
            (b >= 0xAE and b <= 0xFF);
        const cp: u21 = if (direct) @intCast(b) else blk: {
            const v = next_extra;
            next_extra += 1;
            break :blk v;
        };
        if (b == byte) return cp;
    }
    unreachable;
}

fn testFixtureWriteByteTokenizer(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !void {
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"model\":{\"type\":\"BPE\",\"vocab\":{");
    for (0..256) |b| {
        if (b != 0) try out.append(allocator, ',');
        const cp = testFixtureByteCodepoint(@intCast(b));
        var utf8: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &utf8) catch unreachable;
        try out.append(allocator, '"');
        if (n == 1 and (utf8[0] == '"' or utf8[0] == '\\')) try out.append(allocator, '\\');
        try out.appendSlice(allocator, utf8[0..n]);
        try out.append(allocator, '"');
        try out.append(allocator, ':');
        const id_str = try std.fmt.allocPrint(allocator, "{d}", .{b});
        defer allocator.free(id_str);
        try out.appendSlice(allocator, id_str);
    }
    try out.appendSlice(allocator, "},\"merges\":[]},\"added_tokens\":[]}");
    try atomicWriteFile(io, path, out.items);
}

/// Writes a deterministic tiny LFM3 HF checkpoint directory (config.json,
/// tokenizer.json, model.safetensors) used by quantizer integration tests.
pub fn writeTestLfm3Checkpoint(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    kinds: []const lfm3_feed.LayerKind,
) !void {
    const H: usize = 128;
    const inter: usize = 256;
    const vocab: usize = 256;
    const hd: usize = 128;
    const ksize: usize = 7;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fields = std.ArrayList(sw.Field).empty;
    try testFixtureAddF32(a, &fields, "model.embed_tokens.weight", &.{ vocab, H }, 1, false);
    try testFixtureAddF32(a, &fields, "model.embedding_norm.weight", &.{H}, 1, true);
    try testFixtureAddF32(a, &fields, "model.norm.weight", &.{H}, 1, true);
    for (kinds, 0..) |kind, li| {
        const prefix = try std.fmt.allocPrint(a, "model.layers.{d}.", .{li});
        try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}operator_norm.weight", .{prefix}), &.{H}, 1, true);
        try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}post_operator_norm.weight", .{prefix}), &.{H}, 1, true);
        try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}ffn_norm.weight", .{prefix}), &.{H}, 1, true);
        try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}post_ffn_norm.weight", .{prefix}), &.{H}, 1, true);
        try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}feed_forward.w1.weight", .{prefix}), &.{ inter, H }, 2 + li, false);
        try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}feed_forward.w3.weight", .{prefix}), &.{ inter, H }, 3 + li, false);
        try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}feed_forward.w2.weight", .{prefix}), &.{ H, inter }, 4 + li, false);
        switch (kind) {
            .conv => {
                try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}conv.in_proj.weight", .{prefix}), &.{ 3 * H, H }, 5 + li, false);
                try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}conv.conv.weight", .{prefix}), &.{ H, 1, ksize }, 6 + li, false);
                try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}conv.out_proj.weight", .{prefix}), &.{ H, H }, 7 + li, false);
            },
            .full_attention, .sliding_attention => {
                try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}self_attn.q_proj.weight", .{prefix}), &.{ H, H }, 8 + li, false);
                try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}self_attn.k_proj.weight", .{prefix}), &.{ H, H }, 9 + li, false);
                try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}self_attn.v_proj.weight", .{prefix}), &.{ H, H }, 10 + li, false);
                try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}self_attn.gate_proj.weight", .{prefix}), &.{ 1, H }, 11 + li, false);
                try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}self_attn.o_proj.weight", .{prefix}), &.{ H, H }, 12 + li, false);
                try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}self_attn.q_norm.weight", .{prefix}), &.{hd}, 1, true);
                try testFixtureAddF32(a, &fields, try std.fmt.allocPrint(a, "{s}self_attn.k_norm.weight", .{prefix}), &.{hd}, 1, true);
            },
        }
    }
    const weights_path = try pathJoin(a, dir_path, "model.safetensors");
    try sw.write(allocator, io, weights_path, fields.items);

    var cfg = std.ArrayList(u8).empty;
    try cfg.appendSlice(a, "{\"architectures\":[\"Lfm3ForCausalLM\"],\"model_type\":\"lfm3\",\"hidden_size\":128,\"intermediate_size\":256,\"head_dim\":128,\"num_attention_heads\":1,\"num_key_value_heads\":1,\"num_hidden_layers\":");
    const num_layers = try std.fmt.allocPrint(a, "{d}", .{kinds.len});
    try cfg.appendSlice(a, num_layers);
    try cfg.appendSlice(a, ",\"vocab_size\":256,\"conv_L_cache\":7,\"sliding_window\":256,\"norm_eps\":1e-05,\"use_sandwich_norm\":true,\"tie_word_embeddings\":true,\"rope_parameters\":{\"full_attention\":{\"partial_rotary_factor\":0.5,\"rope_theta\":1000000.0,\"rope_type\":\"default\"},\"sliding_attention\":{\"rope_theta\":10000.0,\"rope_type\":\"default\"}},\"layer_types\":[");
    for (kinds, 0..) |kind, i| {
        if (i != 0) try cfg.append(a, ',');
        const name = switch (kind) {
            .conv => "conv",
            .full_attention => "full_attention",
            .sliding_attention => "sliding_attention",
        };
        try cfg.append(a, '"');
        try cfg.appendSlice(a, name);
        try cfg.append(a, '"');
    }
    try cfg.appendSlice(a, "]}");
    const cfg_path = try pathJoin(a, dir_path, "config.json");
    try atomicWriteFile(io, cfg_path, cfg.items);
    const tok_path = try pathJoin(a, dir_path, "tokenizer.json");
    try testFixtureWriteByteTokenizer(allocator, io, tok_path);
}

fn testHi4AppendFieldsFromFile(
    arena: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    fields: *std.ArrayList(hi4.TensorField),
) !void {
    const bytes = try readFileAlloc(io, arena, path, 256 * 1024 * 1024);
    var sf = try SafetensorsFile.openBytes(std.testing.allocator, io, bytes);
    defer sf.deinit();
    const header_len_u64 = std.mem.readInt(u64, sf.bytes[0..8], .little);
    const data_base = 8 + @as(usize, @intCast(header_len_u64));
    var it = sf.entries.iterator();
    while (it.next()) |entry| {
        const meta = entry.value_ptr.*;
        const dtype = try hi4.FieldDType.fromSafetensorsName(meta.dtype.name());
        const shape_copy = try arena.alloc(usize, meta.shape.len);
        if (meta.shape.len > 0) @memcpy(shape_copy, meta.shape);
        const start = data_base + meta.data_start;
        const end = data_base + meta.data_end;
        if (end > sf.bytes.len or start > end) return error.InvalidSafetensors;
        try fields.append(arena, .{
            .name = try arena.dupe(u8, entry.key_ptr.*),
            .dtype = dtype,
            .shape = shape_copy,
            .data = sf.bytes[start..end],
        });
    }
}

fn testHi4AppendFieldsFromShardedDir(
    arena: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    fields: *std.ArrayList(hi4.TensorField),
) !void {
    const index_path = try pathJoin(arena, dir, "model.safetensors.index.json");
    var index = try readJsonFile(arena, io, index_path, 16 * 1024 * 1024);
    _ = &index;
    const wm = index.get("weight_map") orelse return error.InvalidSafetensors;
    if (wm.* != .object) return error.InvalidSafetensors;
    var shard_names = std.ArrayList([]const u8).empty;
    var seen = std.StringHashMap(void).init(arena);
    var it = wm.object.iterator();
    while (it.next()) |entry| {
        const shard = entry.value_ptr.asString() orelse return error.InvalidSafetensors;
        if (seen.contains(shard)) continue;
        try seen.put(shard, {});
        try shard_names.append(arena, shard);
    }
    std.mem.sort([]const u8, shard_names.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    for (shard_names.items) |shard| {
        const shard_path = try pathJoin(arena, dir, shard);
        try testHi4AppendFieldsFromFile(arena, io, shard_path, fields);
    }
}

fn testHi4FindField(fields: []const hi4.TensorField, name: []const u8) ?*const hi4.TensorField {
    for (fields) |*f| {
        if (std.mem.eql(u8, f.name, name)) return f;
    }
    return null;
}

test "quantizeRunBackend hi4 executes recipe, decodes finite, and matches sharded output" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const model_dir = try pathJoin(alloc, root, "model");
    defer alloc.free(model_dir);
    try testEnsureDir(io, alloc, model_dir);
    const rows: usize = 128;
    const cols: usize = 128;
    try writeTestLfm3Checkpoint(alloc, io, model_dir, &.{.full_attention});
    const corpus_text = "hi4 pipeline calibration corpus for tiny lfm3 model\n";
    const corpus_path = try pathJoin(alloc, root, "calib.txt");
    defer alloc.free(corpus_path);
    try testWriteFile(io, corpus_path, corpus_text);
    var hash_ctx = std.crypto.hash.sha2.Sha256.init(.{});
    hash_ctx.update(corpus_text);
    var hash_digest: [32]u8 = undefined;
    hash_ctx.final(&hash_digest);
    const expected_hash = std.fmt.bytesToHex(hash_digest, .lower);

    const single_dst = try pathJoin(alloc, root, "single");
    defer alloc.free(single_dst);
    const single_recipe = try std.fmt.allocPrint(
        alloc,
        "{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"format_version\":\"hi4\",\"calib\":[\"{s}\"],\"calib_seqs\":1,\"seq_len\":16,\"allow_short_calib\":true,\"devices\":[\"cpu\"],\"qad\":true,\"verify\":false,\"allow_nonproduction\":true,\"target_bpw\":3.5}}}}",
        .{ model_dir, single_dst, corpus_path },
    );
    defer alloc.free(single_recipe);
    var single_doc = try parseJson(alloc, single_recipe);
    defer single_doc.deinit(alloc);
    var single_rc = try configFromDict(alloc, &single_doc, null);
    defer single_rc.deinit();
    try std.testing.expectEqualStrings("hi4", single_rc.format_version);
    var single_report = try executeRun(alloc, io, &single_rc, quantizeRunBackend(), null, .{});
    defer single_report.deinit(alloc);
    try std.testing.expectEqualStrings("hi4", single_report.getString("quant_method").?);
    try std.testing.expectEqualStrings("hi4", single_report.getString("version").?);
    try std.testing.expectEqualStrings("hi4", single_report.getString("format_version").?);
    try std.testing.expectEqual(@as(i64, 7), single_report.getInteger("quantized_layers").?);
    try std.testing.expectEqual(@as(i64, 10), single_report.getInteger("non_quant_tensors").?);
    try std.testing.expectEqual(@as(i64, 10 * rows * cols), single_report.getInteger("weights").?);
    try std.testing.expect(single_report.getFloat("actual_quant_bpw").? > 0.0);
    try std.testing.expect(single_report.getFloat("bpw").? > 0.0);
    if (single_report.getFloat("sqnr_min_db")) |sqnr| {
        try std.testing.expect(std.math.isFinite(sqnr));
    }
    try std.testing.expectEqual(true, single_report.getBool("calibrated").?);
    try std.testing.expectEqual(true, single_report.getBool("gptq").?);
    try std.testing.expectEqual(true, single_report.getBool("act_order").?);
    try std.testing.expectEqual(true, single_report.getBool("qad").?);
    try std.testing.expectEqual(true, single_report.getBool("activation_qad").?);
    try std.testing.expectEqual(@as(i64, 32), single_report.getInteger("group_size").?);
    try std.testing.expectEqualStrings(&expected_hash, single_report.getString("corpus_hash").?);
    const report_stats = single_report.getArray("hessian_stats").?;
    try std.testing.expectEqual(@as(usize, 7), report_stats.len);
    var saw_q_stat = false;
    for (report_stats) |stat| {
        const stat_name = stat.getString("name").?;
        try std.testing.expectEqual(@as(i64, 16), stat.getInteger("samples").?);
        try std.testing.expect(stat.getFloat("trace").? > 0.0);
        if (std.mem.eql(u8, stat_name, "model.layers.0.self_attn.q_proj.weight")) {
            saw_q_stat = true;
        }
    }
    try std.testing.expect(saw_q_stat);

    const missing_dst = try pathJoin(alloc, root, "missing-hi4");
    defer alloc.free(missing_dst);
    const missing_recipe = try std.fmt.allocPrint(
        alloc,
        "{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"format_version\":\"hi4\",\"devices\":[\"cpu\"],\"qad\":true,\"verify\":false,\"allow_nonproduction\":true,\"target_bpw\":3.5}}}}",
        .{ model_dir, missing_dst },
    );
    defer alloc.free(missing_recipe);
    var missing_doc = try parseJson(alloc, missing_recipe);
    defer missing_doc.deinit(alloc);
    var missing_rc = try configFromDict(alloc, &missing_doc, null);
    defer missing_rc.deinit();
    try std.testing.expectError(
        error.Hi4CalibrationRequired,
        executeRun(alloc, io, &missing_rc, quantizeRunBackend(), null, .{}),
    );
    try std.testing.expect(!(try pathExists(io, alloc, missing_dst)));

    const manifest_path = try pathJoin(alloc, single_dst, "hi2_run.json");
    defer alloc.free(manifest_path);
    try std.testing.expect(try pathIsFile(io, alloc, manifest_path));
    var manifest = try readJsonFile(alloc, io, manifest_path, 64 * 1024 * 1024);
    defer manifest.deinit(alloc);
    try std.testing.expectEqualStrings("succeeded", manifest.getString("state").?);
    try std.testing.expectEqualStrings("hi4", manifest.get("config").?.getString("format_version").?);
    try std.testing.expectEqualStrings("hi4", manifest.get("result").?.getString("quant_method").?);
    try std.testing.expectEqual(@as(i64, 7), manifest.get("result").?.getInteger("quantized_layers").?);
    try std.testing.expectEqual(true, manifest.get("result").?.getBool("calibrated").?);
    try std.testing.expectEqual(true, manifest.get("result").?.getBool("activation_qad").?);
    try std.testing.expectEqualStrings(&expected_hash, manifest.get("result").?.getString("corpus_hash").?);

    const out_cfg_path = try pathJoin(alloc, single_dst, "config.json");
    defer alloc.free(out_cfg_path);
    const out_cfg_bytes = try readFileAlloc(io, alloc, out_cfg_path, 4 * 1024 * 1024);
    defer alloc.free(out_cfg_bytes);
    var out_cfg = try parseJson(alloc, out_cfg_bytes);
    defer out_cfg.deinit(alloc);
    try std.testing.expectEqualStrings("lfm3", out_cfg.getString("model_type").?);
    const qcfg = out_cfg.get("quantization_config").?;
    try std.testing.expectEqualStrings("hi4", qcfg.getString("quant_method").?);
    try std.testing.expectEqualStrings("hi4", qcfg.getString("version").?);
    try std.testing.expectEqual(@as(i64, 32), qcfg.getInteger("group_size").?);
    try std.testing.expectEqual(@as(i64, 32), qcfg.getInteger("activation_group_size").?);
    try std.testing.expectEqualStrings("per_token_asym_int4", qcfg.getString("activation_quant").?);
    try std.testing.expectEqualStrings("had", qcfg.getString("rotation").?);
    try std.testing.expect(qcfg.getFloat("bpw").? > 0.0);
    try std.testing.expectEqual(true, qcfg.getBool("calibrated").?);
    try std.testing.expectEqual(true, qcfg.getBool("gptq").?);
    try std.testing.expectEqual(true, qcfg.getBool("act_order").?);
    try std.testing.expectEqual(true, qcfg.getBool("act_order_gptq").?);
    try std.testing.expectEqual(true, qcfg.getBool("qad").?);
    try std.testing.expectEqual(true, qcfg.getBool("activation_qad").?);
    try std.testing.expectEqualStrings(&expected_hash, qcfg.getString("corpus_hash").?);
    const qcfg_stats = qcfg.getArray("hessian_stats").?;
    try std.testing.expectEqual(@as(usize, 7), qcfg_stats.len);
    var saw_qcfg_stat = false;
    for (qcfg_stats) |stat| {
        if (std.mem.eql(u8, stat.getString("name").?, "model.layers.0.self_attn.q_proj.weight")) {
            saw_qcfg_stat = true;
        }
    }
    try std.testing.expect(saw_qcfg_stat);

    const report_path = try pathJoin(alloc, single_dst, hi4.HI4_REPORT_FILENAME);
    defer alloc.free(report_path);
    const report_bytes = try readFileAlloc(io, alloc, report_path, 4 * 1024 * 1024);
    defer alloc.free(report_bytes);
    var disk_report = try hi4.exportReportFromJson(alloc, report_bytes);
    defer disk_report.deinit(alloc);
    try std.testing.expectEqualStrings(hi4.HI4_QUANT_METHOD, disk_report.quant_method);
    try std.testing.expectEqualStrings(hi4.HI4_VERSION, disk_report.version);
    try std.testing.expectEqual(@as(usize, 7), disk_report.quantized_layers);
    try std.testing.expectEqual(@as(usize, 10), disk_report.non_quant_tensors);
    try std.testing.expectEqual(@as(u64, 10 * rows * cols), disk_report.weights);
    try std.testing.expect(disk_report.bpw > 0.0);
    try std.testing.expect(disk_report.calibrated);
    try std.testing.expect(disk_report.gptq);
    try std.testing.expect(disk_report.act_order);
    try std.testing.expect(disk_report.qad);
    try std.testing.expect(disk_report.activation_qad);
    try std.testing.expectEqual(@as(usize, 32), disk_report.group_size);
    try std.testing.expectEqualStrings(&expected_hash, disk_report.corpus_hash);
    var disk_report_json = try parseJson(alloc, report_bytes);
    defer disk_report_json.deinit(alloc);
    try std.testing.expectEqual(
        @as(usize, 7),
        disk_report_json.getArray("hessian_stats").?.len,
    );

    const single_st = try pathJoin(alloc, single_dst, "model.safetensors");
    defer alloc.free(single_st);
    try std.testing.expect(try pathIsFile(io, alloc, single_st));
    var single_arena = std.heap.ArenaAllocator.init(alloc);
    defer single_arena.deinit();
    var single_fields = std.ArrayList(hi4.TensorField).empty;
    try testHi4AppendFieldsFromFile(single_arena.allocator(), io, single_st, &single_fields);
    const hi4_weight_name = "model.layers.0.self_attn.q_proj.hi4_weight";
    const row_scale_name = "model.layers.0.self_attn.q_proj.hi4_row_scale";
    const group_scale_name = "model.layers.0.self_attn.q_proj.hi4_group_scale";
    const rot_signs_name = "model.layers.0.self_attn.q_proj.hi4_rot_signs";
    try std.testing.expect(testHi4FindField(single_fields.items, "model.layers.0.self_attn.q_proj.weight") == null);
    const weight_field = testHi4FindField(single_fields.items, hi4_weight_name) orelse return error.MissingHi4Weight;
    try std.testing.expectEqual(hi4.FieldDType.i32, weight_field.dtype);
    try std.testing.expectEqualSlices(usize, &.{ rows, cols / 8 }, weight_field.shape);
    const row_scale_field = testHi4FindField(single_fields.items, row_scale_name) orelse return error.MissingHi4RowScale;
    try std.testing.expectEqual(hi4.FieldDType.f16, row_scale_field.dtype);
    try std.testing.expectEqualSlices(usize, &.{rows}, row_scale_field.shape);
    const group_scale_field = testHi4FindField(single_fields.items, group_scale_name) orelse return error.MissingHi4GroupScale;
    try std.testing.expectEqual(hi4.FieldDType.f8_e4m3, group_scale_field.dtype);
    try std.testing.expectEqualSlices(usize, &.{ rows, cols / hi4.HI4_GROUP }, group_scale_field.shape);
    const rot_signs_field = testHi4FindField(single_fields.items, rot_signs_name) orelse return error.MissingHi4RotSigns;
    try std.testing.expectEqual(hi4.FieldDType.i8, rot_signs_field.dtype);
    const norm_field = testHi4FindField(single_fields.items, "model.layers.0.operator_norm.weight") orelse return error.MissingNormField;
    try std.testing.expectEqual(hi4.FieldDType.f32, norm_field.dtype);
    try std.testing.expectEqualSlices(usize, &.{cols}, norm_field.shape);

    var single_loaded = try hi4.loadDequantizedHi4(alloc, out_cfg_bytes, single_fields.items);
    defer single_loaded.deinit();
    const single_weight = (try single_loaded.getF32("model.layers.0.self_attn.q_proj.weight")) orelse
        return error.MissingLoadedWeight;
    try std.testing.expectEqual(rows * cols, single_weight.len);
    for (single_weight) |v| try std.testing.expect(std.math.isFinite(v));
    // Verify pipeline output uses canonical midrise16 (not twos16) on non-escaped columns.
    {
        const wf = weight_field;
        const rsf = row_scale_field;
        const gsf = group_scale_field;
        const sgnf = rot_signs_field;
        const ecf = testHi4FindField(single_fields.items, "model.layers.0.self_attn.q_proj.hi4_esc_cols") orelse return error.MissingHi4EscCols;
        const ecwf = testHi4FindField(single_fields.items, "model.layers.0.self_attn.q_proj.hi4_esc_col_weight8") orelse return error.MissingHi4EscColWeight8;
        const ecsf = testHi4FindField(single_fields.items, "model.layers.0.self_attn.q_proj.hi4_esc_col_scale") orelse return error.MissingHi4EscColScale;
        const parts: hi4.Hi4ByteParts = .{
            .weight = wf.data,
            .row_scale = rsf.data,
            .group_scale = gsf.data,
            .esc_cols = ecf.data,
            .esc_col_weight8 = ecwf.data,
            .esc_col_scale = ecsf.data,
        };
        const twos_rot = try alloc.alloc(f32, rows * cols);
        defer alloc.free(twos_rot);
        try hi4.dequantizeHi4BytesIntoMode(parts, rows, cols, hi4.HI4_GROUP, false, false, try hi4.F32Mut.init(twos_rot, rows, cols));
        try hi4_act_qad.unrotateActivationHadInPlace(twos_rot, rows, cols, hi4.HI4_ROT, std.mem.bytesAsSlice(i8, sgnf.data));
        const src_model_path = try pathJoin(alloc, model_dir, "model.safetensors");
        defer alloc.free(src_model_path);
        var src_sf = try SafetensorsFile.open(alloc, io, src_model_path);
        defer src_sf.deinit();
        var src_t = try src_sf.loadTensor(alloc, "model.layers.0.self_attn.q_proj.weight");
        defer src_t.deinit();
        const src_f32 = try src_t.toF32Alloc(alloc);
        defer alloc.free(src_f32);
        const esc_slice = std.mem.bytesAsSlice(i32, ecf.data);
        var mid_err: f64 = 0.0;
        var twos_err: f64 = 0.0;
        for (0..rows) |r| {
            for (0..cols) |c| {
                var is_esc = false;
                for (esc_slice) |ec| {
                    if (@as(usize, @intCast(ec)) == c) {
                        is_esc = true;
                        break;
                    }
                }
                if (is_esc) continue;
                const idx = r * cols + c;
                const dm: f64 = @as(f64, src_f32[idx]) - @as(f64, single_weight[idx]);
                const dt: f64 = @as(f64, src_f32[idx]) - @as(f64, twos_rot[idx]);
                mid_err += dm * dm;
                twos_err += dt * dt;
            }
        }
        try std.testing.expect(mid_err < twos_err);
    }

    const shard_dst = try pathJoin(alloc, root, "sharded");
    defer alloc.free(shard_dst);
    const shard_recipe = try std.fmt.allocPrint(
        alloc,
        "{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"format_version\":\"hi4\",\"calib\":[\"{s}\"],\"calib_seqs\":1,\"seq_len\":16,\"allow_short_calib\":true,\"devices\":[\"cpu\"],\"qad\":true,\"verify\":false,\"allow_nonproduction\":true,\"target_bpw\":3.5,\"shard_bytes\":200000}}}}",
        .{ model_dir, shard_dst, corpus_path },
    );
    defer alloc.free(shard_recipe);
    var shard_doc = try parseJson(alloc, shard_recipe);
    defer shard_doc.deinit(alloc);
    var shard_rc = try configFromDict(alloc, &shard_doc, null);
    defer shard_rc.deinit();
    try std.testing.expectEqual(@as(?usize, 200000), shard_rc.shard_bytes);
    var shard_report = try executeRun(alloc, io, &shard_rc, quantizeRunBackend(), null, .{});
    defer shard_report.deinit(alloc);
    try std.testing.expectEqual(@as(i64, 7), shard_report.getInteger("quantized_layers").?);
    try std.testing.expectApproxEqAbs(
        single_report.getFloat("actual_quant_bpw").?,
        shard_report.getFloat("actual_quant_bpw").?,
        1e-12,
    );
    const index_path = try pathJoin(alloc, shard_dst, "model.safetensors.index.json");
    defer alloc.free(index_path);
    try std.testing.expect(try pathIsFile(io, alloc, index_path));
    const shard_plain_st = try pathJoin(alloc, shard_dst, "model.safetensors");
    defer alloc.free(shard_plain_st);
    try std.testing.expect(!(try pathIsFile(io, alloc, shard_plain_st)));
    const shard_entries = try listDirAlloc(alloc, io, shard_dst);
    defer freeNameList(alloc, shard_entries);
    var shard_file_count: usize = 0;
    for (shard_entries) |entry_name| {
        if (std.mem.startsWith(u8, entry_name, "model-") and std.mem.endsWith(u8, entry_name, ".safetensors")) {
            shard_file_count += 1;
        }
    }
    try std.testing.expect(shard_file_count >= 2);

    const shard_cfg_path = try pathJoin(alloc, shard_dst, "config.json");
    defer alloc.free(shard_cfg_path);
    const shard_cfg_bytes = try readFileAlloc(io, alloc, shard_cfg_path, 4 * 1024 * 1024);
    defer alloc.free(shard_cfg_bytes);
    var shard_cfg = try parseJson(alloc, shard_cfg_bytes);
    defer shard_cfg.deinit(alloc);
    try std.testing.expectEqualStrings("hi4", shard_cfg.get("quantization_config").?.getString("quant_method").?);

    var sharded_arena = std.heap.ArenaAllocator.init(alloc);
    defer sharded_arena.deinit();
    var sharded_fields = std.ArrayList(hi4.TensorField).empty;
    try testHi4AppendFieldsFromShardedDir(sharded_arena.allocator(), io, shard_dst, &sharded_fields);
    try std.testing.expectEqual(single_fields.items.len, sharded_fields.items.len);
    for (single_fields.items) |sf| {
        const hf = testHi4FindField(sharded_fields.items, sf.name) orelse return error.MissingShardedField;
        try std.testing.expectEqual(sf.dtype, hf.dtype);
        try std.testing.expectEqualSlices(usize, sf.shape, hf.shape);
        try std.testing.expectEqualSlices(u8, sf.data, hf.data);
    }
    var sharded_loaded = try hi4.loadDequantizedHi4(alloc, shard_cfg_bytes, sharded_fields.items);
    defer sharded_loaded.deinit();
    const sharded_weight = (try sharded_loaded.getF32("model.layers.0.self_attn.q_proj.weight")) orelse
        return error.MissingLoadedWeight;
    try std.testing.expectEqual(single_weight.len, sharded_weight.len);
    for (single_weight, sharded_weight) |a, b| try std.testing.expectEqual(a, b);

    const bad_dst = try pathJoin(alloc, root, "bad-hi4");
    defer alloc.free(bad_dst);
    const bad_recipe = try std.fmt.allocPrint(
        alloc,
        "{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"format_version\":\"hi4\",\"devices\":[\"cpu\"],\"qad\":false,\"allow_nonproduction\":true,\"row_table_quant\":\"int8row\"}}}}",
        .{ model_dir, bad_dst },
    );
    defer alloc.free(bad_recipe);
    var bad_doc = try parseJson(alloc, bad_recipe);
    defer bad_doc.deinit(alloc);
    var bad_rc = try configFromDict(alloc, &bad_doc, null);
    defer bad_rc.deinit();
    try std.testing.expectError(
        error.UnsupportedRowTableQuantize,
        executeRun(alloc, io, &bad_rc, quantizeRunBackend(), null, .{}),
    );
    try std.testing.expect(!(try pathExists(io, alloc, bad_dst)));
    var bad_ver_doc = try parseJson(
        alloc,
        "{\"schema_version\":1,\"config\":{\"src\":\"m\",\"dst\":\"d\",\"format_version\":\"hi4-bad\"}}",
    );
    defer bad_ver_doc.deinit(alloc);
    try std.testing.expectError(error.UnsupportedFormatVersion, configFromDict(alloc, &bad_ver_doc, null));

    for ([_][]const u8{ "4", "4.0", "4.1", "v4", "v4.1", "hi2v4", "hi2v4.1" }) |legacy_v4| {
        const legacy_json = try std.fmt.allocPrint(
            alloc,
            "{{\"schema_version\":1,\"config\":{{\"src\":\"m\",\"dst\":\"d\",\"format_version\":\"{s}\"}}}}",
            .{legacy_v4},
        );
        defer alloc.free(legacy_json);
        var legacy_doc = try parseJson(alloc, legacy_json);
        defer legacy_doc.deinit(alloc);
        try std.testing.expectError(error.UnsupportedFormatVersion, configFromDict(alloc, &legacy_doc, null));
    }

    const raw_calib_path = try pathJoin(alloc, root, "raw_acts.f32");
    defer alloc.free(raw_calib_path);
    const raw_sample = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    try testWriteFile(io, raw_calib_path, std.mem.sliceAsBytes(&raw_sample));
    const raw_dst = try pathJoin(alloc, root, "raw-hi4");
    defer alloc.free(raw_dst);
    const raw_recipe = try std.fmt.allocPrint(
        alloc,
        "{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"format_version\":\"hi4\",\"calib\":[\"{s}\"],\"allow_short_calib\":true,\"devices\":[\"cpu\"],\"qad\":true,\"allow_nonproduction\":true}}}}",
        .{ model_dir, raw_dst, raw_calib_path },
    );
    defer alloc.free(raw_recipe);
    var raw_doc = try parseJson(alloc, raw_recipe);
    defer raw_doc.deinit(alloc);
    var raw_rc = try configFromDict(alloc, &raw_doc, null);
    defer raw_rc.deinit();
    try std.testing.expectError(
        error.Hi4CalibrationCorpusRequired,
        executeRun(alloc, io, &raw_rc, quantizeRunBackend(), null, .{}),
    );
    try std.testing.expect(!(try pathExists(io, alloc, raw_dst)));
}

fn testFixtureAddHi2V6Proj(
    a: std.mem.Allocator,
    fields: *std.ArrayList(sw.Field),
    prefix: []const u8,
    rows: usize,
    cols: usize,
    seed: usize,
) !void {
    const n_rt = rows / 16;
    const n_kt = cols / 16;
    if (rows % 16 != 0 or cols % 16 != 0 or rows == 0 or cols == 0) return error.InvalidHi2V6Shape;
    const n_tiles = n_rt * n_kt;
    const n_words = n_tiles * 12;
    const words = try a.alloc(u32, n_words);
    for (words, 0..) |*w, i| {
        const x: u32 = @intCast(i + 1 + seed * 131);
        w.* = (x *% 2654435761) ^ (0x9e3779b9 +% @as(u32, @intCast(seed)));
    }
    const codes_shape = try a.alloc(usize, 1);
    codes_shape[0] = n_words;
    try fields.append(a, .{
        .name = try std.fmt.allocPrint(a, "{s}.hi2v6_codes", .{prefix}),
        .dtype = "I32",
        .shape = codes_shape,
        .data = std.mem.sliceAsBytes(words),
    });
    const ids = try a.alloc(u8, n_rt);
    @memset(ids, 0);
    const ids_shape = try a.alloc(usize, 1);
    ids_shape[0] = n_rt;
    try fields.append(a, .{
        .name = try std.fmt.allocPrint(a, "{s}.hi2v6_tile_code_id", .{prefix}),
        .dtype = "U8",
        .shape = ids_shape,
        .data = ids,
    });
    const rs = try a.alloc(f32, rows);
    @memset(rs, 0.001);
    const rs_shape = try a.alloc(usize, 1);
    rs_shape[0] = rows;
    try fields.append(a, .{
        .name = try std.fmt.allocPrint(a, "{s}.hi2v6_row_scale", .{prefix}),
        .dtype = "F32",
        .shape = rs_shape,
        .data = std.mem.sliceAsBytes(rs),
    });
}

pub fn writeTestLfm3Hi2V6Checkpoint(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
) !void {
    try testEnsureDir(io, allocator, dir);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const H: usize = 128;
    const vocab: usize = 256;
    var fields = std.ArrayList(sw.Field).empty;
    try testFixtureAddF32(a, &fields, "model.embed_tokens.weight", &.{ vocab, H }, 1, false);
    try testFixtureAddF32(a, &fields, "model.embedding_norm.weight", &.{H}, 1, true);
    try testFixtureAddF32(a, &fields, "model.norm.weight", &.{H}, 1, true);
    try testFixtureAddF32(a, &fields, "model.layers.0.operator_norm.weight", &.{H}, 1, true);
    try testFixtureAddF32(a, &fields, "model.layers.0.post_operator_norm.weight", &.{H}, 1, true);
    try testFixtureAddF32(a, &fields, "model.layers.0.ffn_norm.weight", &.{H}, 1, true);
    try testFixtureAddF32(a, &fields, "model.layers.0.post_ffn_norm.weight", &.{H}, 1, true);
    try testFixtureAddF32(a, &fields, "model.layers.0.self_attn.q_norm.weight", &.{8}, 1, true);
    try testFixtureAddF32(a, &fields, "model.layers.0.self_attn.k_norm.weight", &.{8}, 1, true);

    const projs = [_]struct { name: []const u8, rows: usize, cols: usize }{
        .{ .name = "model.layers.0.self_attn.q_proj", .rows = 128, .cols = 128 },
        .{ .name = "model.layers.0.self_attn.k_proj", .rows = 32, .cols = 128 },
        .{ .name = "model.layers.0.self_attn.v_proj", .rows = 32, .cols = 128 },
        .{ .name = "model.layers.0.self_attn.gate_proj", .rows = 16, .cols = 128 },
        .{ .name = "model.layers.0.self_attn.o_proj", .rows = 128, .cols = 128 },
        .{ .name = "model.layers.0.feed_forward.w1", .rows = 256, .cols = 128 },
        .{ .name = "model.layers.0.feed_forward.w3", .rows = 256, .cols = 128 },
        .{ .name = "model.layers.0.feed_forward.w2", .rows = 128, .cols = 256 },
    };
    for (projs, 0..) |p, i| {
        try testFixtureAddHi2V6Proj(a, &fields, p.name, p.rows, p.cols, i + 1);
    }
    const st_path = try pathJoin(a, dir, "model.safetensors");
    try sw.write(allocator, io, st_path, fields.items);

    const cfg_text =
        "{\"architectures\":[\"Lfm3ForCausalLM\"],\"model_type\":\"lfm3\",\"hidden_size\":128,\"intermediate_size\":256," ++
        "\"head_dim\":8,\"num_attention_heads\":16,\"num_key_value_heads\":4,\"num_hidden_layers\":1,\"vocab_size\":256," ++
        "\"conv_L_cache\":7,\"sliding_window\":64,\"norm_eps\":1e-05,\"use_sandwich_norm\":true,\"tie_word_embeddings\":true," ++
        "\"rope_parameters\":{\"full_attention\":{\"partial_rotary_factor\":0.5,\"rope_theta\":1000000.0,\"rope_type\":\"default\"}," ++
        "\"sliding_attention\":{\"rope_theta\":10000.0,\"rope_type\":\"default\"}},\"layer_types\":[\"full_attention\"]," ++
        "\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.2\",\"outer_svh\":true,\"rot_in\":128," ++
        "\"rot_out\":1,\"col_seed\":305419896,\"row_seed\":2654435769,\"activation_quant\":\"pertok_sym_int8\"," ++
        "\"tile\":[16,16],\"qad\":false}}";
    const cfg_path = try pathJoin(a, dir, "config.json");
    try atomicWriteFile(io, cfg_path, cfg_text);
    const tok_path = try pathJoin(a, dir, "tokenizer.json");
    try testFixtureWriteByteTokenizer(allocator, io, tok_path);
}

test "qad-model runs tiny HI2 v6 checkpoint through full QAD and reloads export" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const model_dir = try pathJoin(alloc, root, "model");
    defer alloc.free(model_dir);
    const calib_path = try pathJoin(alloc, root, "calib.txt");
    defer alloc.free(calib_path);
    const out_dir = try pathJoin(alloc, root, "out");
    defer alloc.free(out_dir);

    try writeTestLfm3Hi2V6Checkpoint(alloc, io, model_dir);
    const calib_text = try alloc.alloc(u8, qad_run.QAD_MIN_CALIB_TOKENS_DENSE);
    defer alloc.free(calib_text);
    @memset(calib_text, 'a');
    try testWriteFile(io, calib_path, calib_text);

    const calib_slice = [_][]const u8{calib_path};
    const opts = QadModelOptions{
        .src = model_dir,
        .dst = out_dir,
        .calib = &calib_slice,
        .steps = 1,
        .seq_len = 64,
        .eval_seqs = 1,
        .bootstrap_samples = 16,
        .bootstrap_block_tokens = 8,
    };
    var report = try runQadModel(alloc, io, &opts, null);
    defer report.deinit(alloc);
    try std.testing.expectEqualStrings(qad_eval.GATE_SCHEMA, report.getString("gate_schema").?);
    try std.testing.expectEqual(@as(i64, 8), report.getInteger("layer_count").?);
    try std.testing.expectEqual(@as(i64, 8), report.getInteger("quantized_layers").?);
    try std.testing.expect(report.getInteger("calibration_tokens").? >= @as(i64, qad_run.QAD_MIN_CALIB_TOKENS_DENSE));
    try std.testing.expect(report.getBool("qad").?);
    try std.testing.expect(report.getBool("bitstream_preserved").?);
    try std.testing.expect(report.get("qad_off") != null);
    try std.testing.expect(report.get("qad_on") != null);
    try std.testing.expect(report.get("checks") != null);
    try std.testing.expect(report.get("checks").?.getBool("bitstream_invariant").?);
    try std.testing.expect(report.get("bitstream").?.getBool("invariant").?);
    try std.testing.expect(report.get("export").?.getBool("reloaded").?);
    try std.testing.expect(report.get("export").?.getBool("codes_preserved").?);
    try std.testing.expect(report.get("export").?.getBool("row_scales_updated").?);
    try std.testing.expect(report.get("qad_off").?.get("ppl_quant") != null);
    try std.testing.expect(report.get("qad_off").?.get("mean_kl") != null);
    try std.testing.expect(report.get("qad_on").?.get("ppl_quant") != null);
    try std.testing.expect(report.get("qad_on").?.get("mean_kl") != null);
    try std.testing.expect(report.get("qad_on").?.get("top1_agree") != null);

    const report_path = try pathJoin(alloc, out_dir, "qad_report.json");
    defer alloc.free(report_path);
    const gate_path = try pathJoin(alloc, out_dir, "qad_gate.json");
    defer alloc.free(gate_path);
    const run_path = try pathJoin(alloc, out_dir, "qad_run.json");
    defer alloc.free(run_path);
    try std.testing.expect(try pathIsFile(io, alloc, report_path));
    try std.testing.expect(try pathIsFile(io, alloc, gate_path));
    try std.testing.expect(try pathIsFile(io, alloc, run_path));
    const st_out = try pathJoin(alloc, out_dir, "model.safetensors");
    defer alloc.free(st_out);
    try std.testing.expect(try pathIsFile(io, alloc, st_out));

    var reloaded = try qad_model.load(alloc, io, out_dir);
    defer reloaded.deinit();
    try std.testing.expectEqual(qad_model.CheckpointKind.hi2_v6, reloaded.kind);
    try std.testing.expectEqual(@as(usize, 8), reloaded.model().layers.len);
    var probe: [4]u32 = .{ 97, 97, 97, 97 };
    var logits: [4 * 256]f32 = undefined;
    try reloaded.forwardQadLogits(&probe, &logits);
    try std.testing.expect(qad_run.isFiniteSlice(&logits));

    try std.testing.expectError(error.QadCalibrationRequired, runQadModel(alloc, io, &.{
        .src = model_dir,
        .dst = out_dir,
        .calib = &.{},
    }, null));
    const missing_path = try pathJoin(alloc, root, "missing_calib.txt");
    defer alloc.free(missing_path);
    const missing_calib = [_][]const u8{missing_path};
    try std.testing.expectError(error.CalibrationFileNotFound, runQadModel(alloc, io, &.{
        .src = model_dir,
        .dst = out_dir,
        .calib = &missing_calib,
        .steps = 1,
        .seq_len = 64,
        .eval_seqs = 1,
        .bootstrap_samples = 4,
        .bootstrap_block_tokens = 2,
    }, null));
    const short_path = try pathJoin(alloc, root, "short.txt");
    defer alloc.free(short_path);
    try testWriteFile(io, short_path, "too short");
    const short_calib = [_][]const u8{short_path};
    const short_out = try pathJoin(alloc, root, "short_out");
    defer alloc.free(short_out);
    try std.testing.expectError(error.InsufficientCalibrationTokens, runQadModel(alloc, io, &.{
        .src = model_dir,
        .dst = short_out,
        .calib = &short_calib,
        .steps = 1,
        .seq_len = 64,
        .eval_seqs = 1,
        .bootstrap_samples = 4,
        .bootstrap_block_tokens = 2,
    }, null));

    const pipeline_out = try pathJoin(alloc, root, "pipeline_out");
    defer alloc.free(pipeline_out);
    const recipe_text = try std.fmt.allocPrint(
        alloc,
        "{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"format_version\":\"qad\",\"calib\":[\"{s}\"],\"qad_steps\":1,\"seq_len\":64,\"eval_seqs\":1,\"devices\":[\"cpu\"],\"qad\":true,\"verify\":false,\"allow_nonproduction\":true}}}}",
        .{ model_dir, pipeline_out, calib_path },
    );
    defer alloc.free(recipe_text);
    var recipe_doc = try parseJson(alloc, recipe_text);
    defer recipe_doc.deinit(alloc);
    var rc = try configFromDict(alloc, &recipe_doc, null);
    defer rc.deinit();
    var pipeline_report = try executeRun(alloc, io, &rc, quantizeRunBackend(), null, .{});
    defer pipeline_report.deinit(alloc);
    try std.testing.expectEqualStrings("qad", pipeline_report.getString("format_version").?);
    try std.testing.expectEqual(@as(i64, 8), pipeline_report.getInteger("quantized_layers").?);
    try std.testing.expect(pipeline_report.getInteger("calibration_tokens").? >= @as(i64, qad_run.QAD_MIN_CALIB_TOKENS_DENSE));
    try std.testing.expect(pipeline_report.get("export") != null);
}

test "quantizeRunBackend quantizes sharded MXFP4 experts and MXFP8 dense" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const model_dir = try pathJoin(alloc, root, "mx_model");
    defer alloc.free(model_dir);
    const dst = try pathJoin(alloc, root, "mx_out");
    defer alloc.free(dst);
    try std.Io.Dir.cwd().createDirPath(io, model_dir);

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var shard1 = std.ArrayList(sw.Field).empty;
    var shard2 = std.ArrayList(sw.Field).empty;

    const dense_bytes = try a.alloc(u8, 32 * 128);
    for (dense_bytes, 0..) |*b, i| b.* = @intCast(0x38 + (i % 5));
    const dense_scale = try a.alloc(u8, 32 * 4);
    @memset(dense_scale, 127);
    try shard1.append(a, .{
        .name = "layers.0.self_attn.q_proj.weight",
        .dtype = "F8_E4M3",
        .shape = &[_]usize{ 32, 128 },
        .data = dense_bytes,
    });
    try shard1.append(a, .{
        .name = "layers.0.self_attn.q_proj.scale",
        .dtype = "F8_E8M0",
        .shape = &[_]usize{ 32, 4 },
        .data = dense_scale,
    });
    var norm_vals: [128]f32 = undefined;
    @memset(&norm_vals, 1.0);
    try shard1.append(a, .{
        .name = "layers.0.norm.weight",
        .dtype = "F32",
        .shape = &[_]usize{128},
        .data = std.mem.sliceAsBytes(&norm_vals),
    });

    for (0..2) |expert| {
        for ([_][]const u8{ "w1", "w2" }) |proj| {
            const weight = try a.alloc(u8, 32 * 64);
            for (weight, 0..) |*b, i| {
                const lo: u8 = @intCast((i + expert + 1) % 16);
                const hi: u8 = @intCast((i * 3 + expert) % 16);
                b.* = lo | (hi << 4);
            }
            const scale = try a.alloc(u8, 32 * 4);
            @memset(scale, 127);
            const prefix = try std.fmt.allocPrint(a, "layers.0.ffn.experts.{d}.{s}", .{ expert, proj });
            try shard2.append(a, .{
                .name = try std.fmt.allocPrint(a, "{s}.weight", .{prefix}),
                .dtype = "I8",
                .shape = &[_]usize{ 32, 64 },
                .data = weight,
            });
            try shard2.append(a, .{
                .name = try std.fmt.allocPrint(a, "{s}.scale", .{prefix}),
                .dtype = "U8",
                .shape = &[_]usize{ 32, 4 },
                .data = scale,
            });
        }
    }

    const shard1_name = "model-00001-of-00002.safetensors";
    const shard2_name = "model-00002-of-00002.safetensors";
    const shard1_path = try pathJoin(alloc, model_dir, shard1_name);
    defer alloc.free(shard1_path);
    const shard2_path = try pathJoin(alloc, model_dir, shard2_name);
    defer alloc.free(shard2_path);
    try sw.write(alloc, io, shard1_path, shard1.items);
    try sw.write(alloc, io, shard2_path, shard2.items);

    var index_buf = std.Io.Writer.Allocating.init(alloc);
    defer index_buf.deinit();
    var jw: std.json.Stringify = .{ .writer = &index_buf.writer, .options = .{} };
    try jw.beginObject();
    try jw.objectField("weight_map");
    try jw.beginObject();
    for (shard1.items) |field| {
        try jw.objectField(field.name);
        try jw.write(shard1_name);
    }
    for (shard2.items) |field| {
        try jw.objectField(field.name);
        try jw.write(shard2_name);
    }
    try jw.endObject();
    try jw.endObject();
    const index_path = try pathJoin(alloc, model_dir, "model.safetensors.index.json");
    defer alloc.free(index_path);
    try atomicWriteFile(io, index_path, index_buf.written());
    const cfg_path = try pathJoin(alloc, model_dir, "config.json");
    defer alloc.free(cfg_path);
    try atomicWriteFile(io, cfg_path,
        \\{"model_type":"deepseek_v4.1_flash","architectures":["DeepseekV41ForCausalLM"],"hidden_size":128,"num_hidden_layers":1}
    );

    var rc = try RunConfig.init(alloc, model_dir, dst);
    defer rc.deinit();
    rc.allow_nonproduction = true;
    rc.target_bpw = 3.5;
    rc.qad = false;
    rc.verify = false;
    var report = try executeRun(alloc, io, &rc, quantizeRunBackend(), null, .{});
    defer report.deinit(alloc);
    try std.testing.expectEqual(@as(i64, 5), report.getInteger("quantized_layers").?);
    const out_model = try pathJoin(alloc, dst, "model.safetensors");
    defer alloc.free(out_model);
    try std.testing.expect(try pathIsFile(io, alloc, out_model));
    var sf = try SafetensorsFile.open(alloc, io, out_model);
    defer sf.deinit();
    try std.testing.expect(sf.entries.contains("layers.0.self_attn.q_proj.hi2v6_codes"));
    try std.testing.expect(sf.entries.contains("layers.0.ffn.experts.1.w2.hi2v6_codes"));
    try std.testing.expect(sf.entries.contains("layers.0.norm.weight"));
}

test "quantizeRunBackend text-only skips engram shard and writes accounting" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const model_dir = try pathJoin(alloc, root, "text_model");
    defer alloc.free(model_dir);
    const dst = try pathJoin(alloc, root, "text_out");
    defer alloc.free(dst);
    try std.Io.Dir.cwd().createDirPath(io, model_dir);

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var body_fields = std.ArrayList(sw.Field).empty;
    var engram_fields = std.ArrayList(sw.Field).empty;

    const dense_bytes = try a.alloc(u8, 32 * 128);
    for (dense_bytes, 0..) |*b, i| b.* = @intCast(0x38 + (i % 5));
    const scale = try a.alloc(u8, 32 * 4);
    @memset(scale, 127);
    try body_fields.append(a, .{
        .name = "layers.0.self_attn.q_proj.weight",
        .dtype = "F8_E4M3",
        .shape = &[_]usize{ 32, 128 },
        .data = dense_bytes,
    });
    try body_fields.append(a, .{
        .name = "layers.0.self_attn.q_proj.scale",
        .dtype = "F8_E8M0",
        .shape = &[_]usize{ 32, 4 },
        .data = scale,
    });
    var norm_vals: [128]f32 = undefined;
    @memset(&norm_vals, 1.0);
    try body_fields.append(a, .{
        .name = "layers.0.norm.weight",
        .dtype = "F32",
        .shape = &[_]usize{128},
        .data = std.mem.sliceAsBytes(&norm_vals),
    });

    const engram_bytes = try a.alloc(u8, 256 * 256);
    @memset(engram_bytes, 0x38);
    const engram_scale = try a.alloc(u8, 256 * 8);
    @memset(engram_scale, 127);
    try engram_fields.append(a, .{
        .name = "layers.0.engram.embed.weight",
        .dtype = "F8_E4M3",
        .shape = &[_]usize{ 256, 256 },
        .data = engram_bytes,
    });
    try engram_fields.append(a, .{
        .name = "layers.0.engram.embed.scale",
        .dtype = "F8_E8M0",
        .shape = &[_]usize{ 256, 8 },
        .data = engram_scale,
    });

    const body_name = "model-00001-of-00002.safetensors";
    const engram_name = "model-00002-of-00002.safetensors";
    const body_path = try pathJoin(alloc, model_dir, body_name);
    defer alloc.free(body_path);
    const engram_path = try pathJoin(alloc, model_dir, engram_name);
    defer alloc.free(engram_path);
    try sw.write(alloc, io, body_path, body_fields.items);
    try sw.write(alloc, io, engram_path, engram_fields.items);

    var index_buf = std.Io.Writer.Allocating.init(alloc);
    defer index_buf.deinit();
    var jw: std.json.Stringify = .{ .writer = &index_buf.writer, .options = .{} };
    try jw.beginObject();
    try jw.objectField("weight_map");
    try jw.beginObject();
    for (body_fields.items) |field| {
        try jw.objectField(field.name);
        try jw.write(body_name);
    }
    for (engram_fields.items) |field| {
        try jw.objectField(field.name);
        try jw.write(engram_name);
    }
    try jw.endObject();
    try jw.endObject();
    const index_path = try pathJoin(alloc, model_dir, "model.safetensors.index.json");
    defer alloc.free(index_path);
    try atomicWriteFile(io, index_path, index_buf.written());
    const cfg_path = try pathJoin(alloc, model_dir, "config.json");
    defer alloc.free(cfg_path);
    try atomicWriteFile(io, cfg_path,
        \\{"model_type":"deepseek_v4.1_flash","architectures":["DeepseekV41ForCausalLM"],"hidden_size":128,"num_hidden_layers":1,"engram_layer_ids":[0],"vision_config":{"hidden_size":16}}
    );

    var rc = try RunConfig.init(alloc, model_dir, dst);
    defer rc.deinit();
    rc.allow_nonproduction = true;
    rc.target_bpw = 3.5;
    rc.qad = false;
    rc.verify = false;
    rc.text_only = true;
    var report = try executeRun(alloc, io, &rc, quantizeRunBackend(), null, .{});
    defer report.deinit(alloc);
    try std.testing.expectEqual(@as(i64, 1), report.getInteger("quantized_layers").?);
    try std.testing.expectEqual(true, report.getBool("text_only").?);
    try std.testing.expectEqual(@as(i64, 1), report.getInteger("skipped_shards").?);
    try std.testing.expectEqual(@as(i64, 2), report.getInteger("skipped_tensors").?);
    try std.testing.expect(report.getInteger("skipped_bytes").? >= @as(i64, @intCast(engram_bytes.len + engram_scale.len)));
    try std.testing.expect(report.getInteger("source_bytes_read").? > 0);
    try std.testing.expect(report.getInteger("source_bytes_read").? < @as(i64, @intCast(engram_bytes.len)));
    try std.testing.expect(report.getInteger("output_bytes_written").? > 0);

    const out_cfg_path = try pathJoin(alloc, dst, "config.json");
    defer alloc.free(out_cfg_path);
    var out_cfg = try readJsonFile(alloc, io, out_cfg_path, 4 * 1024 * 1024);
    defer out_cfg.deinit(alloc);
    try std.testing.expectEqual(true, out_cfg.getBool("text_only").?);
    try std.testing.expect(out_cfg.get("engram_layer_ids") == null);
    try std.testing.expect(out_cfg.get("vision_config") == null);
    const qcfg = out_cfg.get("quantization_config").?;
    try std.testing.expectEqual(true, qcfg.getBool("text_only").?);
    try std.testing.expect(qcfg.get("exclude_tensors") != null);
    try std.testing.expectEqual(@as(i64, 1), qcfg.getInteger("skipped_shards").?);
    try std.testing.expectEqual(@as(i64, 2), qcfg.getInteger("skipped_tensors").?);

    const out_model = try pathJoin(alloc, dst, "model.safetensors");
    defer alloc.free(out_model);
    var sf = try SafetensorsFile.open(alloc, io, out_model);
    defer sf.deinit();
    var it = sf.entries.keyIterator();
    while (it.next()) |name| {
        try std.testing.expect(std.mem.indexOf(u8, name.*, "engram") == null);
    }
    try std.testing.expect(sf.entries.contains("layers.0.self_attn.q_proj.hi2v6_codes"));
    try std.testing.expect(sf.entries.contains("layers.0.norm.weight"));
}

test "RunConfig.final_kl defaults to 0 and opt-in emits shared warning via LogSink" {
    var rc = RunConfig{
        .arena = std.heap.ArenaAllocator.init(std.testing.allocator),
        .child_allocator = std.testing.allocator,
        .src = "src",
        .dst = "dst",
    };
    defer rc.arena.deinit();
    try std.testing.expectEqual(@as(i64, 0), rc.final_kl);
    const Capture = struct {
        saw_warn: bool = false,
        fn onLog(ctx: ?*anyopaque, msg: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            if (std.mem.indexOf(u8, msg, "final_kl") != null and
                std.mem.indexOf(u8, msg, "disabled by default") != null and
                std.mem.indexOf(u8, msg, "not recommended") != null)
            {
                self.saw_warn = true;
            }
        }
    };
    var cap = Capture{};
    const sink = LogSink{ .context = &cap, .func = Capture.onLog };
    try std.testing.expect(logOrWarnFinalKl(std.testing.allocator, sink, "final_kl"));
    try std.testing.expect(cap.saw_warn);
    try std.testing.expect(!logOrWarnFinalKl(std.testing.allocator, null, "final_kl"));
    try std.testing.expect(!logOrWarnFinalKl(std.testing.allocator, LogSink{}, "final_kl"));
}
