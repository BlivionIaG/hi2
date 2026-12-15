// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Pure-Zig port of `hi2/service.py`, `hi2/mcp_server.py`, and
//! `hi2/mcp_tasks.py`.
//!
//! Workspace policy, durable job state, and execution contracts live in
//! `pipeline.zig` and are imported rather than duplicated. This module owns the
//! adapter-facing request/response models, strict MCP input validation, tool and
//! resource dispatch, durable job handoff, the Tasks extension projection, and
//! adapter error mapping.

const std = @import("std");
const pipeline = @import("pipeline.zig");

pub const JsonObject = pipeline.JsonObject;
pub const JsonValue = pipeline.JsonValue;
pub const RunConfig = pipeline.RunConfig;
pub const WorkspacePolicy = pipeline.WorkspacePolicy;
pub const JobStore = pipeline.JobStore;
pub const Progress = pipeline.Progress;
pub const ResolvedConfig = pipeline.ResolvedConfig;
pub const RunBackend = pipeline.RunBackend;
pub const ResolveOptions = pipeline.ResolveOptions;

pub const SCHEMA_VERSION: u32 = pipeline.SCHEMA_VERSION;
pub const SDK_VERSION: []const u8 = "2.3.0";
pub const SERVER_NAME: []const u8 = "hi2";
pub const SERVER_VERSION: []const u8 = "1";
pub const SERVER_INSTRUCTIONS: []const u8 =
    "Local rooted checkpoints only. Plan first. Long operations return durable jobs. " ++
    "Cancellation is cooperative. Numerical quality is not native runtime support.";
pub const MAX_RESOURCE_BYTES: usize = 32768;
pub const MAX_PAGE_BYTES: i64 = 16384;
pub const MAX_EVENTS_PER_PAGE: i64 = 16;
pub const MAX_CURSOR: i64 = 9_007_199_254_740_991;
pub const MAX_METADATA_BYTES: usize = 4 * 1024 * 1024;

pub const EXTENSION_ID: []const u8 = "io.modelcontextprotocol/tasks";
pub const PROTOCOL_VERSION: []const u8 = "2026-07-28";

pub const INVALID_PARAMS: i32 = -32602;
pub const INTERNAL_ERROR: i32 = -32603;
pub const METHOD_NOT_FOUND: i32 = -32601;
pub const MISSING_REQUIRED_CLIENT_CAPABILITY: i32 = -32021;

pub const RESOURCE_JOB_STATUS_TEMPLATE: []const u8 = "hi2://jobs/{job_id}/status";
pub const RESOURCE_JOB_EVENTS_TEMPLATE: []const u8 = "hi2://jobs/{job_id}/events{?cursor,limit}";
pub const RESOURCE_JOB_LOG_TEMPLATE: []const u8 = "hi2://jobs/{job_id}/log{?cursor,limit}";
pub const RESOURCE_ARTIFACT_TEMPLATE: []const u8 = "hi2://artifacts/{artifact_id}/{kind}{?cursor,limit}";

pub const ResourceTemplate = struct {
    uri_template: []const u8,
    mime_type: []const u8 = "application/json",
};

pub const RESOURCE_TEMPLATES = [_]ResourceTemplate{
    .{ .uri_template = RESOURCE_JOB_STATUS_TEMPLATE },
    .{ .uri_template = RESOURCE_JOB_EVENTS_TEMPLATE },
    .{ .uri_template = RESOURCE_JOB_LOG_TEMPLATE },
    .{ .uri_template = RESOURCE_ARTIFACT_TEMPLATE },
};

// ---------------------------------------------------------------------------
// Service enums and shared projections
// ---------------------------------------------------------------------------

pub const JobState = enum {
    queued,
    running,
    cancelling,
    succeeded,
    failed,
    cancelled,
    interrupted,

    pub fn asString(self: JobState) []const u8 {
        return @tagName(self);
    }

    pub fn parse(value: []const u8) !JobState {
        if (std.mem.eql(u8, value, "queued")) return .queued;
        if (std.mem.eql(u8, value, "running")) return .running;
        if (std.mem.eql(u8, value, "cancelling")) return .cancelling;
        if (std.mem.eql(u8, value, "succeeded")) return .succeeded;
        if (std.mem.eql(u8, value, "failed")) return .failed;
        if (std.mem.eql(u8, value, "cancelled")) return .cancelled;
        if (std.mem.eql(u8, value, "interrupted")) return .interrupted;
        return error.InvalidJobState;
    }
};

pub const Operation = enum {
    quantize,
    quality,
    validate,
    portable,

    pub fn asString(self: Operation) []const u8 {
        return @tagName(self);
    }

    pub fn parse(value: []const u8) !Operation {
        if (std.mem.eql(u8, value, "quantize")) return .quantize;
        if (std.mem.eql(u8, value, "quality")) return .quality;
        if (std.mem.eql(u8, value, "validate")) return .validate;
        if (std.mem.eql(u8, value, "portable")) return .portable;
        return error.InvalidOperation;
    }
};

pub const CancellationState = enum {
    requested,
    cancelled,
    already_finished,

    pub fn asString(self: CancellationState) []const u8 {
        return @tagName(self);
    }

    pub fn parse(value: []const u8) !CancellationState {
        if (std.mem.eql(u8, value, "requested")) return .requested;
        if (std.mem.eql(u8, value, "cancelled")) return .cancelled;
        if (std.mem.eql(u8, value, "already_finished")) return .already_finished;
        return error.InvalidCancellationState;
    }
};

pub const TaskStatus = enum {
    working,
    input_required,
    completed,
    failed,
    cancelled,

    pub fn asString(self: TaskStatus) []const u8 {
        return @tagName(self);
    }
};

pub const Tool = enum {
    hi2_inspect,
    hi2_plan,
    hi2_quantize,
    hi2_qad,
    hi2_evaluate,
    hi2_status,
    hi2_cancel,
    hi2_validate,
    hi2_portable,

    pub fn name(self: Tool) []const u8 {
        return @tagName(self);
    }

    pub fn readonly(self: Tool) bool {
        return switch (self) {
            .hi2_inspect, .hi2_plan, .hi2_status => true,
            else => false,
        };
    }

    pub fn description(self: Tool) []const u8 {
        return switch (self) {
            .hi2_inspect => "Inspect safetensors metadata only; artifact validation is a separate durable job.",
            .hi2_plan => "Validate and plan without quantizing or creating an output checkpoint.",
            .hi2_quantize => "Submit quantization and return immediately with a reconnectable job ID.",
            .hi2_qad => "Submit full-model LFM3 QAD refinement on a quantized HI2 v6 checkpoint and return a job ID.",
            .hi2_evaluate => "Submit held-out dense numerical quality evaluation, not a native runtime benchmark.",
            .hi2_status => "Read compact durable status after reconnect; use resources to page evidence.",
            .hi2_cancel => "Request cooperative cancellation; cancelling does not mean the worker exited.",
            .hi2_validate => "Submit structural artifact validation; never validate synchronously in the transport.",
            .hi2_portable => "Submit portable artifact export with rooted local tokenizer assets.",
        };
    }

    pub fn arguments(self: Tool) []const ArgSpec {
        return switch (self) {
            .hi2_inspect => &[_]ArgSpec{
                .{ .name = "path", .required = true },
                .{ .name = "kind", .required = false },
            },
            .hi2_plan => &[_]ArgSpec{.{ .name = "recipe", .required = true }},
            .hi2_quantize, .hi2_qad => &[_]ArgSpec{
                .{ .name = "recipe", .required = true },
                .{ .name = "idempotency_key", .required = true },
            },
            .hi2_evaluate => &[_]ArgSpec{
                .{ .name = "request", .required = true },
                .{ .name = "idempotency_key", .required = true },
            },
            .hi2_status, .hi2_cancel => &[_]ArgSpec{.{ .name = "job_id", .required = true }},
            .hi2_validate => &[_]ArgSpec{
                .{ .name = "path", .required = true },
                .{ .name = "idempotency_key", .required = true },
            },
            .hi2_portable => &[_]ArgSpec{
                .{ .name = "src", .required = true },
                .{ .name = "out", .required = true },
                .{ .name = "idempotency_key", .required = true },
                .{ .name = "assets_from", .required = false },
            },
        };
    }
};

pub const ArgSpec = struct {
    name: []const u8,
    required: bool,
};

pub const TOOLS = [_]Tool{
    .hi2_inspect,
    .hi2_plan,
    .hi2_quantize,
    .hi2_qad,
    .hi2_evaluate,
    .hi2_status,
    .hi2_cancel,
    .hi2_validate,
    .hi2_portable,
};

pub const TASK_TOOLS = [_][]const u8{ "hi2_quantize", "hi2_evaluate" };

fn findTool(name: []const u8) ?Tool {
    for (TOOLS) |tool| {
        if (std.mem.eql(u8, name, tool.name())) return tool;
    }
    return null;
}

pub fn resolveTool(name: []const u8) ?Tool {
    return findTool(name);
}

pub fn isTaskTool(name: []const u8) bool {
    for (TASK_TOOLS) |item| {
        if (std.mem.eql(u8, name, item)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Error mapping
// ---------------------------------------------------------------------------

pub const ToolError = struct {
    code: []const u8,
    message: []const u8,

    pub fn text(self: ToolError) []const u8 {
        return self.message;
    }
};

pub const JsonRpcError = struct {
    code: i32,
    message: []const u8,
    required_extension: ?[]const u8 = null,
};

pub const RESOURCE_DENIED_MESSAGE: []const u8 =
    "resource_denied: unknown ID/type, unavailable evidence or invalid page bounds";

pub const ResourceError = struct {
    code: i32 = INTERNAL_ERROR,
    message: []const u8 = RESOURCE_DENIED_MESSAGE,
};

pub fn resourceFailure(_: anyerror) ResourceError {
    return .{};
}

pub const ResourceOutcome = union(enum) {
    ok: []u8,
    denied: ResourceError,
};

fn workspaceMessage(code: []const u8) []const u8 {
    if (std.mem.eql(u8, code, "invalid_path")) return "a nonempty absolute path or registered ID is required";
    if (std.mem.eql(u8, code, "unconfigured_root")) return "this resource kind has no configured roots";
    if (std.mem.eql(u8, code, "path_escape")) return "path escapes the configured resource roots";
    if (std.mem.eql(u8, code, "invalid_kind")) return "unsupported workspace resource kind";
    if (std.mem.eql(u8, code, "unknown_id")) return "workspace ID is not registered";
    if (std.mem.eql(u8, code, "id_kind")) return "workspace ID has the wrong resource kind";
    if (std.mem.eql(u8, code, "invalid_state")) return "operator state must be a private, operator-owned 0700 directory";
    if (std.mem.eql(u8, code, "state_busy")) return "workspace registrations are busy";
    if (std.mem.eql(u8, code, "invalid_recipe")) return "recipe contains unknown or invalid settings";
    if (std.mem.eql(u8, code, "forbidden_field")) return "credentials and executable capabilities are operator-only";
    if (std.mem.eql(u8, code, "input_output_overlap")) return "output resources must not overlap input roots";
    if (std.mem.eql(u8, code, "untrusted_cache")) return "private application state is not a tool resource";
    return "workspace resource request was denied";
}

pub fn toolErrorFromError(err: anyerror) ToolError {
    if (pipeline.workspaceErrorCode(err)) |code| {
        return .{ .code = code, .message = workspaceMessage(code) };
    }
    return switch (err) {
        error.UnknownJob => .{
            .code = "unknown_job",
            .message = "no job is registered with that ID",
        },
        else => .{
            .code = "invalid_request",
            .message = "invalid_request: check the recipe, resource roots, idempotency key and local input files",
        },
    };
}

pub fn missingClientExtensionError() JsonRpcError {
    return .{
        .code = MISSING_REQUIRED_CLIENT_CAPABILITY,
        .message = "Client did not declare required extension 'io.modelcontextprotocol/tasks'",
        .required_extension = EXTENSION_ID,
    };
}

pub fn taskErrorFromError(err: anyerror) JsonRpcError {
    return switch (err) {
        error.UnknownJob, error.InvalidJobId => .{
            .code = INVALID_PARAMS,
            .message = "Unknown or invalid task ID",
        },
        error.UnknownTaskState, error.InvalidJobState => .{
            .code = INTERNAL_ERROR,
            .message = "Unknown durable job state",
        },
        error.MissingRequiredClientCapability => missingClientExtensionError(),
        else => .{
            .code = INTERNAL_ERROR,
            .message = "Internal task error",
        },
    };
}

// ---------------------------------------------------------------------------
// Models and response projections
// ---------------------------------------------------------------------------

pub const ResourceReference = struct {
    name: []u8,
    uri: []u8,

    pub fn deinit(self: *ResourceReference, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        allocator.free(self.uri);
        self.* = undefined;
    }

    pub fn toJson(self: *const ResourceReference, allocator: std.mem.Allocator) !JsonValue {
        var obj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = obj };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPutString(allocator, &obj, "name", self.name);
        try pipeline.jsonObjectPutString(allocator, &obj, "uri", self.uri);
        return .{ .object = obj };
    }
};

pub fn freeResourceReferences(allocator: std.mem.Allocator, refs: []ResourceReference) void {
    for (refs) |*r| r.deinit(allocator);
    allocator.free(refs);
}

pub const JobHandle = struct {
    allocator: std.mem.Allocator,
    schema_version: i64 = 1,
    job_id: []u8,
    state: JobState,
    operation: Operation,
    created_at: f64,
    updated_at: f64,
    request_digest: []u8,
    cancellation: ?CancellationState,
    result: JsonValue,
    error_value: JsonValue,
    resources: []ResourceReference,

    pub fn deinit(self: *JobHandle) void {
        const allocator = self.allocator;
        allocator.free(self.job_id);
        allocator.free(self.request_digest);
        self.result.deinit(allocator);
        self.error_value.deinit(allocator);
        freeResourceReferences(allocator, self.resources);
        self.* = undefined;
    }

    pub fn toJson(self: *const JobHandle, allocator: std.mem.Allocator) !JsonValue {
        var obj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = obj };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPut(allocator, &obj, "schema_version", .{ .integer = self.schema_version });
        try pipeline.jsonObjectPutString(allocator, &obj, "job_id", self.job_id);
        try pipeline.jsonObjectPutString(allocator, &obj, "state", self.state.asString());
        try pipeline.jsonObjectPutString(allocator, &obj, "operation", self.operation.asString());
        try pipeline.jsonObjectPut(allocator, &obj, "created_at", .{ .float = self.created_at });
        try pipeline.jsonObjectPut(allocator, &obj, "updated_at", .{ .float = self.updated_at });
        try pipeline.jsonObjectPutString(allocator, &obj, "request_digest", self.request_digest);
        if (self.cancellation) |c| {
            try pipeline.jsonObjectPutString(allocator, &obj, "cancellation", c.asString());
        } else {
            try pipeline.jsonObjectPut(allocator, &obj, "cancellation", .null);
        }
        try pipeline.jsonObjectPut(allocator, &obj, "result", try pipeline.cloneJson(allocator, &self.result));
        try pipeline.jsonObjectPut(allocator, &obj, "error", try pipeline.cloneJson(allocator, &self.error_value));
        const refs = try allocator.alloc(JsonValue, self.resources.len);
        var filled: usize = 0;
        errdefer {
            for (refs[0..filled]) |*item| item.deinit(allocator);
            allocator.free(refs);
        }
        for (self.resources) |*ref| {
            refs[filled] = try ref.toJson(allocator);
            filled += 1;
        }
        try pipeline.jsonObjectPut(allocator, &obj, "resources", .{ .array = refs });
        return .{ .object = obj };
    }
};

pub const Inspection = struct {
    allocator: std.mem.Allocator,
    schema_version: i64 = 1,
    resource_id: []u8,
    kind: []u8,
    summary: JsonValue,
    resources: []ResourceReference,

    pub fn deinit(self: *Inspection) void {
        const allocator = self.allocator;
        allocator.free(self.resource_id);
        allocator.free(self.kind);
        self.summary.deinit(allocator);
        freeResourceReferences(allocator, self.resources);
        self.* = undefined;
    }

    pub fn toJson(self: *const Inspection, allocator: std.mem.Allocator) !JsonValue {
        var obj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = obj };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPut(allocator, &obj, "schema_version", .{ .integer = self.schema_version });
        try pipeline.jsonObjectPutString(allocator, &obj, "resource_id", self.resource_id);
        try pipeline.jsonObjectPutString(allocator, &obj, "kind", self.kind);
        try pipeline.jsonObjectPut(allocator, &obj, "summary", try pipeline.cloneJson(allocator, &self.summary));
        const refs = try allocator.alloc(JsonValue, self.resources.len);
        var filled: usize = 0;
        errdefer {
            for (refs[0..filled]) |*item| item.deinit(allocator);
            allocator.free(refs);
        }
        for (self.resources) |*ref| {
            refs[filled] = try ref.toJson(allocator);
            filled += 1;
        }
        try pipeline.jsonObjectPut(allocator, &obj, "resources", .{ .array = refs });
        return .{ .object = obj };
    }
};

pub const PlanSummary = struct {
    allocator: std.mem.Allocator,
    schema_version: i64 = 1,
    summary: JsonValue,
    output_ids: [][]u8,

    pub fn deinit(self: *PlanSummary) void {
        const allocator = self.allocator;
        self.summary.deinit(allocator);
        for (self.output_ids) |id| allocator.free(id);
        allocator.free(self.output_ids);
        self.* = undefined;
    }

    pub fn toJson(self: *const PlanSummary, allocator: std.mem.Allocator) !JsonValue {
        var obj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = obj };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPut(allocator, &obj, "schema_version", .{ .integer = self.schema_version });
        try pipeline.jsonObjectPut(allocator, &obj, "summary", try pipeline.cloneJson(allocator, &self.summary));
        const ids = try allocator.alloc(JsonValue, self.output_ids.len);
        var filled: usize = 0;
        errdefer {
            for (ids[0..filled]) |*item| item.deinit(allocator);
            allocator.free(ids);
        }
        for (self.output_ids) |id| {
            ids[filled] = try pipeline.jsonString(allocator, id);
            filled += 1;
        }
        try pipeline.jsonObjectPut(allocator, &obj, "output_ids", .{ .array = ids });
        return .{ .object = obj };
    }
};

pub const Evaluation = struct {
    allocator: std.mem.Allocator,
    src: []u8,
    dst: []u8,
    text: []u8,
    excluded: [][]u8,
    max_kld: ?f64,
    max_ppl_ratio: ?f64,
    samples: i64,
    seq_len: i64,
    device: []u8,
    dtype: []u8,

    pub fn deinit(self: *Evaluation) void {
        const allocator = self.allocator;
        allocator.free(self.src);
        allocator.free(self.dst);
        allocator.free(self.text);
        for (self.excluded) |p| allocator.free(p);
        allocator.free(self.excluded);
        allocator.free(self.device);
        allocator.free(self.dtype);
        self.* = undefined;
    }

    pub fn toJson(self: *const Evaluation, allocator: std.mem.Allocator) !JsonValue {
        var obj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = obj };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPutString(allocator, &obj, "src", self.src);
        try pipeline.jsonObjectPutString(allocator, &obj, "dst", self.dst);
        try pipeline.jsonObjectPutString(allocator, &obj, "text", self.text);
        {
            const ex = try allocator.alloc(JsonValue, self.excluded.len);
            var filled: usize = 0;
            errdefer {
                for (ex[0..filled]) |*item| item.deinit(allocator);
                allocator.free(ex);
            }
            for (self.excluded) |p| {
                ex[filled] = try pipeline.jsonString(allocator, p);
                filled += 1;
            }
            try pipeline.jsonObjectPut(allocator, &obj, "excluded", .{ .array = ex });
        }
        if (self.max_kld) |v| {
            try pipeline.jsonObjectPut(allocator, &obj, "max_kld", .{ .float = v });
        } else {
            try pipeline.jsonObjectPut(allocator, &obj, "max_kld", .null);
        }
        if (self.max_ppl_ratio) |v| {
            try pipeline.jsonObjectPut(allocator, &obj, "max_ppl_ratio", .{ .float = v });
        } else {
            try pipeline.jsonObjectPut(allocator, &obj, "max_ppl_ratio", .null);
        }
        try pipeline.jsonObjectPut(allocator, &obj, "samples", .{ .integer = self.samples });
        try pipeline.jsonObjectPut(allocator, &obj, "seq_len", .{ .integer = self.seq_len });
        try pipeline.jsonObjectPutString(allocator, &obj, "device", self.device);
        try pipeline.jsonObjectPutString(allocator, &obj, "dtype", self.dtype);
        return .{ .object = obj };
    }
};

pub const Task = struct {
    allocator: std.mem.Allocator,
    task_id: []u8,
    status: TaskStatus,
    status_message: ?[]u8 = null,
    created_at: []u8,
    last_updated_at: []u8,
    ttl_ms: ?i64 = null,
    poll_interval_ms: ?i64 = 1000,
    result: ?JsonValue = null,
    error_value: ?JsonValue = null,
    input_requests: ?JsonValue = null,

    pub fn deinit(self: *Task) void {
        const allocator = self.allocator;
        allocator.free(self.task_id);
        if (self.status_message) |m| allocator.free(m);
        allocator.free(self.created_at);
        allocator.free(self.last_updated_at);
        if (self.result) |*v| v.deinit(allocator);
        if (self.error_value) |*v| v.deinit(allocator);
        if (self.input_requests) |*v| v.deinit(allocator);
        self.* = undefined;
    }

    pub fn toWire(self: *const Task, allocator: std.mem.Allocator, creation: bool) !JsonValue {
        var obj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = obj };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPutString(allocator, &obj, "resultType", if (creation) "task" else "complete");
        try pipeline.jsonObjectPutString(allocator, &obj, "taskId", self.task_id);
        try pipeline.jsonObjectPutString(allocator, &obj, "status", self.status.asString());
        if (self.status_message) |m| {
            try pipeline.jsonObjectPutString(allocator, &obj, "statusMessage", m);
        }
        try pipeline.jsonObjectPutString(allocator, &obj, "createdAt", self.created_at);
        try pipeline.jsonObjectPutString(allocator, &obj, "lastUpdatedAt", self.last_updated_at);
        if (self.ttl_ms) |v| {
            try pipeline.jsonObjectPut(allocator, &obj, "ttlMs", .{ .integer = v });
        } else {
            try pipeline.jsonObjectPut(allocator, &obj, "ttlMs", .null);
        }
        if (self.poll_interval_ms) |v| {
            try pipeline.jsonObjectPut(allocator, &obj, "pollIntervalMs", .{ .integer = v });
        }
        if (self.result) |*v| {
            try pipeline.jsonObjectPut(allocator, &obj, "result", try pipeline.cloneJson(allocator, v));
        }
        if (self.error_value) |*v| {
            try pipeline.jsonObjectPut(allocator, &obj, "error", try pipeline.cloneJson(allocator, v));
        }
        if (self.input_requests) |*v| {
            try pipeline.jsonObjectPut(allocator, &obj, "inputRequests", try pipeline.cloneJson(allocator, v));
        }
        return .{ .object = obj };
    }
};

// ---------------------------------------------------------------------------
// JSON helpers, compaction, and bounded pages
// ---------------------------------------------------------------------------

fn objectRemove(allocator: std.mem.Allocator, obj: *JsonObject, key: []const u8) void {
    if (obj.fetchOrderedRemove(key)) |kv| {
        allocator.free(kv.key);
        var value = kv.value;
        value.deinit(allocator);
    }
}

fn codepointCount(s: []const u8) ?usize {
    return std.unicode.utf8CountCodepoints(s) catch null;
}

fn truncateCodepoints(s: []const u8, max_cp: usize) struct { text: []const u8, truncated: bool } {
    var count: usize = 0;
    var i: usize = 0;
    while (i < s.len) {
        if (count == max_cp) return .{ .text = s[0..i], .truncated = true };
        const len = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
        i += @min(len, s.len - i);
        count += 1;
    }
    return .{ .text = s, .truncated = false };
}

const CompactCtx = struct {
    allocator: std.mem.Allocator,
    remaining: i32 = 32,

    fn visit(self: *CompactCtx, value: *const JsonValue, depth: usize) !JsonValue {
        self.remaining -= 1;
        if (self.remaining < 0 or depth > 3) {
            return pipeline.jsonString(self.allocator, "[omitted]");
        }
        switch (value.*) {
            .null => return .null,
            .boolean, .integer, .float => return value.*,
            .string => |s| {
                const cut = truncateCodepoints(s, 256);
                if (!cut.truncated) return pipeline.jsonString(self.allocator, s);
                const suffix = "[truncated]";
                const out = try self.allocator.alloc(u8, cut.text.len + suffix.len);
                @memcpy(out[0..cut.text.len], cut.text);
                @memcpy(out[cut.text.len..], suffix);
                return .{ .string = out };
            },
            .array => |arr| {
                const n = @min(arr.len, 12);
                const out = try self.allocator.alloc(JsonValue, n);
                var filled: usize = 0;
                errdefer {
                    for (out[0..filled]) |*item| item.deinit(self.allocator);
                    self.allocator.free(out);
                }
                for (arr[0..n]) |*child| {
                    out[filled] = try self.visit(child, depth + 1);
                    filled += 1;
                }
                return .{ .array = out };
            },
            .object => |*obj| {
                var out = JsonObject.empty;
                errdefer {
                    var tmp = JsonValue{ .object = out };
                    tmp.deinit(self.allocator);
                }
                var it = obj.iterator();
                var count: usize = 0;
                while (it.next()) |entry| {
                    if (count >= 12) break;
                    count += 1;
                    const key_cut = truncateCodepoints(entry.key_ptr.*, 64);
                    const child = try self.visit(entry.value_ptr, depth + 1);
                    try pipeline.jsonObjectPut(self.allocator, &out, key_cut.text, child);
                }
                return .{ .object = out };
            },
        }
    }
};

pub fn compactJson(allocator: std.mem.Allocator, value: *const JsonValue) !JsonValue {
    if (value.* == .null) return .null;
    var ctx = CompactCtx{ .allocator = allocator };
    var preview = try ctx.visit(value, 0);
    errdefer preview.deinit(allocator);
    if (preview != .object) {
        const inner = preview;
        preview = .null;
        var wrapped = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = wrapped };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPut(allocator, &wrapped, "value", inner);
        preview = .{ .object = wrapped };
    }
    const text = try pipeline.jsonToCompactAlloc(allocator, &preview);
    defer allocator.free(text);
    if (text.len > 4096) {
        preview.deinit(allocator);
        preview = .null;
        var omitted = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = omitted };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPut(allocator, &omitted, "omitted", .{ .boolean = true });
        try pipeline.jsonObjectPutString(allocator, &omitted, "reason", "Read the bounded evidence resources.");
        return .{ .object = omitted };
    }
    return preview;
}

pub fn jsonResource(allocator: std.mem.Allocator, document: *const JsonValue) ![]u8 {
    const text = try pipeline.jsonToCompactAlloc(allocator, document);
    if (text.len > MAX_RESOURCE_BYTES) {
        allocator.free(text);
        return error.ResourceTooLarge;
    }
    return text;
}

pub fn pageBounds(cursor: i64, limit: i64, maximum: i64) !void {
    if (cursor < 0 or cursor > MAX_CURSOR) return error.InvalidPageBounds;
    if (limit < 1 or limit > maximum) return error.InvalidPageBounds;
}

pub fn isArtifactId(value: []const u8) bool {
    const prefix = "artifact:";
    if (!std.mem.startsWith(u8, value, prefix)) return false;
    const rest = value[prefix.len..];
    if (rest.len != 32) return false;
    for (rest) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

fn artifactKindName(kind: []const u8) bool {
    return std.mem.eql(u8, kind, "manifest") or
        std.mem.eql(u8, kind, "report") or
        std.mem.eql(u8, kind, "quality");
}

fn artifactFilesFor(kind: []const u8) ?[]const []const u8 {
    if (std.mem.eql(u8, kind, "manifest")) return &.{ "hi2_run.json", "hi2_portable_manifest.json" };
    if (std.mem.eql(u8, kind, "report")) return &.{ "hi2v6_report.json", "hi2v5_report.json", "hi4_report.json", "qad_report.json", "hi2_report.json" };
    if (std.mem.eql(u8, kind, "quality")) return &.{"hi2_quality.json"};
    return null;
}

pub fn jobResourceUri(allocator: std.mem.Allocator, job_id: []const u8, name: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "hi2://jobs/{s}/{s}", .{ job_id, name });
}

pub fn artifactResourceUri(allocator: std.mem.Allocator, identifier: []const u8, name: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "hi2://artifacts/{s}/{s}", .{ identifier, name });
}

fn makeResourceReference(
    allocator: std.mem.Allocator,
    name: []const u8,
    identifier: []const u8,
    job_id: ?[]const u8,
) !ResourceReference {
    const uri = if (job_id) |jid|
        try jobResourceUri(allocator, jid, name)
    else
        try artifactResourceUri(allocator, identifier, name);
    errdefer allocator.free(uri);
    return .{ .name = try allocator.dupe(u8, name), .uri = uri };
}

pub fn artifactReferences(
    allocator: std.mem.Allocator,
    io: std.Io,
    identifier: []const u8,
    path: []const u8,
) ![]ResourceReference {
    var refs = std.ArrayList(ResourceReference).empty;
    errdefer {
        for (refs.items) |*r| r.deinit(allocator);
        refs.deinit(allocator);
    }
    const kinds = [_][]const u8{ "manifest", "report", "quality" };
    for (kinds) |kind| {
        const files = artifactFilesFor(kind) orelse continue;
        var present = false;
        for (files) |file_name| {
            const full = try pipeline.pathJoin(allocator, path, file_name);
            defer allocator.free(full);
            if (try pipeline.pathIsFile(io, allocator, full)) {
                present = true;
                break;
            }
        }
        if (present) {
            try refs.append(allocator, try makeResourceReference(allocator, kind, identifier, null));
        }
    }
    try refs.append(allocator, try makeResourceReference(allocator, "support", identifier, null));
    return refs.toOwnedSlice(allocator);
}

pub fn filePage(
    allocator: std.mem.Allocator,
    io: std.Io,
    directory: []const u8,
    name: []const u8,
    cursor: i64,
    limit: i64,
) !JsonValue {
    try pageBounds(cursor, limit, MAX_PAGE_BYTES);
    if (name.len == 0 or std.mem.indexOfScalar(u8, name, '/') != null or
        std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, ".."))
    {
        return error.InvalidResource;
    }
    const dir_st = try pipeline.statPath(allocator, io, directory, false);
    const info_dir = dir_st orelse return error.FileNotFound;
    if (info_dir.kind != .dir) return error.InvalidResource;

    var dir = if (std.fs.path.isAbsolute(directory))
        try std.Io.Dir.openDirAbsolute(io, directory, .{ .follow_symlinks = false })
    else
        try std.Io.Dir.cwd().openDir(io, directory, .{ .follow_symlinks = false });
    defer dir.close(io);

    const full = try pipeline.pathJoin(allocator, directory, name);
    defer allocator.free(full);
    const file_st = try pipeline.statPath(allocator, io, full, false);
    const info_file = file_st orelse return error.FileNotFound;
    if (info_file.kind != .file) return error.InvalidResource;

    var file = try dir.openFile(io, name, .{
        .allow_directory = false,
        .follow_symlinks = false,
    });
    defer file.close(io);
    const open_st = try file.stat(io);
    if (open_st.kind != .file or open_st.nlink != 1) return error.InvalidResource;

    const size = open_st.size;
    const cursor_u: u64 = @intCast(cursor);
    var data: []u8 = &.{};
    defer if (data.len > 0) allocator.free(data);
    if (cursor_u < size) {
        const remaining_size = size - cursor_u;
        const want: usize = @intCast(@min(@as(u64, @intCast(limit)), remaining_size));
        data = try allocator.alloc(u8, want);
        const got = try file.readPositionalAll(io, data, cursor_u);
        if (got != want) {
            const trimmed = try allocator.realloc(data, got);
            data = trimmed;
        }
    }

    const encoded_len = std.base64.standard.Encoder.calcSize(data.len);
    const encoded = try allocator.alloc(u8, encoded_len);
    defer allocator.free(encoded);
    const b64 = std.base64.standard.Encoder.encode(encoded, data);

    var obj = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = obj };
        tmp.deinit(allocator);
    }
    try pipeline.jsonObjectPut(allocator, &obj, "schema_version", .{ .integer = 1 });
    try pipeline.jsonObjectPutString(allocator, &obj, "encoding", "base64");
    try pipeline.jsonObjectPutString(allocator, &obj, "data", b64);
    try pipeline.jsonObjectPut(allocator, &obj, "cursor", .{ .integer = cursor });
    const next_cursor = cursor + @as(i64, @intCast(data.len));
    try pipeline.jsonObjectPut(allocator, &obj, "next_cursor", .{ .integer = next_cursor });
    try pipeline.jsonObjectPut(allocator, &obj, "size_bytes", .{ .integer = @intCast(size) });
    try pipeline.jsonObjectPut(allocator, &obj, "eof", .{ .boolean = @as(u64, @intCast(next_cursor)) >= size });
    return .{ .object = obj };
}

// ---------------------------------------------------------------------------
// Service configuration, inspection, and planning
// ---------------------------------------------------------------------------

pub fn configDict(allocator: std.mem.Allocator, rc: *const RunConfig) !JsonValue {
    return pipeline.configDict(rc, allocator);
}

pub fn configFromDict(
    allocator: std.mem.Allocator,
    document: *const JsonValue,
    overrides: ?*const JsonObject,
) !RunConfig {
    return pipeline.configFromDict(allocator, document, overrides);
}

pub fn saveRecipe(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    rc: *const RunConfig,
) !void {
    var config = try configDict(allocator, rc);
    defer config.deinit(allocator);
    var doc = JsonValue{ .object = JsonObject.empty };
    defer doc.deinit(allocator);
    try pipeline.jsonObjectPut(allocator, &doc.object, "schema_version", .{ .integer = SCHEMA_VERSION });
    try pipeline.jsonObjectPut(allocator, &doc.object, "config", try pipeline.cloneJson(allocator, &config));
    try pipeline.atomicWriteJson(allocator, io, path, &doc);
}

pub fn outputPaths(allocator: std.mem.Allocator, rc: *const RunConfig) ![][]const u8 {
    const out = try allocator.alloc([]const u8, 1);
    errdefer allocator.free(out);
    out[0] = try allocator.dupe(u8, rc.dst);
    return out;
}

pub fn freeOutputPaths(allocator: std.mem.Allocator, paths: [][]const u8) void {
    for (paths) |p| allocator.free(p);
    allocator.free(paths);
}

pub fn resolveConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    rc: *const RunConfig,
    options: ResolveOptions,
) !ResolvedConfig {
    return pipeline.resolveConfig(allocator, io, rc, options);
}

pub fn inspectModel(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !JsonValue {
    var info = try pipeline.inspectModel(allocator, io, path);
    defer info.deinit();
    return info.toJson(allocator);
}

pub fn planRun(
    allocator: std.mem.Allocator,
    io: std.Io,
    rc: *const RunConfig,
    options: ResolveOptions,
) !JsonValue {
    return pipeline.planRun(allocator, io, rc, options);
}

pub fn executeRun(
    allocator: std.mem.Allocator,
    io: std.Io,
    rc: *const RunConfig,
    backend: RunBackend,
    progress: ?*Progress,
    options: ResolveOptions,
) !JsonValue {
    return pipeline.executeRun(allocator, io, rc, backend, progress, options);
}

pub fn runIdentity(
    allocator: std.mem.Allocator,
    io: std.Io,
    rc: *const RunConfig,
) !JsonValue {
    return pipeline.runIdentity(allocator, io, rc);
}

pub fn status(
    allocator: std.mem.Allocator,
    io: std.Io,
    workdir: []const u8,
) !JsonValue {
    var record = try pipeline.readRun(allocator, io, workdir);
    errdefer record.deinit(allocator);
    if (record == .object) {
        try pipeline.jsonObjectPut(allocator, &record.object, "schema_version", .{ .integer = SCHEMA_VERSION });
        try pipeline.jsonObjectPutString(
            allocator,
            &record.object,
            "recovery",
            "Replay the recorded configuration only with matching input identities; use fresh output/work paths for changes.",
        );
    }
    return record;
}

pub fn doctor(allocator: std.mem.Allocator, io: std.Io) !JsonValue {
    var env = try pipeline.buildEnvironment(allocator, io, &.{});
    defer env.deinit(allocator);
    var obj = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = obj };
        tmp.deinit(allocator);
    }
    try pipeline.jsonObjectPut(allocator, &obj, "schema_version", .{ .integer = SCHEMA_VERSION });
    try pipeline.jsonObjectPutString(allocator, &obj, "status", "ready");
    try pipeline.jsonObjectPut(allocator, &obj, "cpu_available", .{ .boolean = true });
    if (env == .object) {
        var it = env.object.iterator();
        while (it.next()) |entry| {
            if (obj.getPtr(entry.key_ptr.*) != null) continue;
            try pipeline.jsonObjectPut(allocator, &obj, entry.key_ptr.*, try pipeline.cloneJson(allocator, entry.value_ptr));
        }
    }
    return .{ .object = obj };
}

pub fn inspectArtifact(
    allocator: std.mem.Allocator,
    io: std.Io,
    path_raw: []const u8,
) !JsonValue {
    const path = pipeline.resolvePathAlloc(allocator, io, path_raw, true) catch return error.InvalidPath;
    defer allocator.free(path);
    var result = try inspectModel(allocator, io, path);
    errdefer result.deinit(allocator);
    const reports = [_][]const u8{ "hi2v6_report.json", "hi2v5_report.json", "hi4_report.json", "qad_report.json" };
    for (reports) |name| {
        const full = try pipeline.pathJoin(allocator, path, name);
        defer allocator.free(full);
        if (try pipeline.pathIsFile(io, allocator, full)) {
            var report = try pipeline.readJsonFile(allocator, io, full, 256 * 1024 * 1024);
            defer report.deinit(allocator);
            try pipeline.jsonObjectPut(allocator, &result.object, "report", try pipeline.cloneJson(allocator, &report));
            break;
        }
    }
    const marker = try pipeline.pathJoin(allocator, path, "hi2_run.json");
    defer allocator.free(marker);
    if (try pipeline.pathIsFile(io, allocator, marker)) {
        var run = try pipeline.readJsonFile(allocator, io, marker, 256 * 1024 * 1024);
        defer run.deinit(allocator);
        try pipeline.jsonObjectPut(allocator, &result.object, "run", try pipeline.cloneJson(allocator, &run));
    }
    return result;
}

// ---------------------------------------------------------------------------
// Strict request validation
// ---------------------------------------------------------------------------

fn asStringRange(value: *const JsonValue, min_cp: usize, max_cp: usize) ?[]const u8 {
    const s = value.asString() orelse return null;
    const count = codepointCount(s) orelse return null;
    if (count < min_cp or count > max_cp) return null;
    return s;
}

fn asStrictBool(value: *const JsonValue) ?bool {
    return value.asBool();
}

fn asStrictInt(value: *const JsonValue) ?i64 {
    return value.asInteger();
}

fn asStrictFloat(value: *const JsonValue) ?f64 {
    const f = switch (value.*) {
        .float => |v| v,
        .integer => |v| @as(f64, @floatFromInt(v)),
        else => return null,
    };
    if (!std.math.isFinite(f)) return null;
    return f;
}

fn isEnumString(value: *const JsonValue, options: []const []const u8) bool {
    const s = value.asString() orelse return false;
    for (options) |opt| {
        if (std.mem.eql(u8, s, opt)) return true;
    }
    return false;
}

fn isEnumInt(value: *const JsonValue, options: []const i64) bool {
    const i = value.asInteger() orelse return false;
    for (options) |opt| {
        if (i == opt) return true;
    }
    return false;
}

fn isDevicePattern(s: []const u8) bool {
    if (std.mem.eql(u8, s, "cpu") or std.mem.eql(u8, s, "cuda")) return true;
    if (!std.mem.startsWith(u8, s, "cuda:")) return false;
    const rest = s[5..];
    if (rest.len == 0) return false;
    for (rest) |c| {
        if (c < '0' or c > '9') return false;
    }
    return true;
}

fn optionalNullOrString(value: *const JsonValue, max_cp: usize) bool {
    if (value.* == .null) return true;
    return asStringRange(value, 0, max_cp) != null;
}

fn optionalNullOrPath(value: *const JsonValue) bool {
    if (value.* == .null) return true;
    return asStringRange(value, 1, 4096) != null;
}

fn optionalNullOrIntGe(value: *const JsonValue, min: i64) bool {
    if (value.* == .null) return true;
    const i = asStrictInt(value) orelse return false;
    return i >= min;
}

fn optionalNullOrFloat(value: *const JsonValue, min: f64, strictly_greater: bool) bool {
    if (value.* == .null) return true;
    const f = asStrictFloat(value) orelse return false;
    return if (strictly_greater) f > min else f >= min;
}

pub fn validateRecipeInput(document: *const JsonValue) !void {
    if (document.* != .object) return error.InvalidRecipeInput;
    const doc = &document.object;
    if (doc.count() != 2) return error.InvalidRecipeInput;
    const sv = doc.getPtr("schema_version") orelse return error.InvalidRecipeInput;
    const sv_i = asStrictInt(sv) orelse return error.InvalidRecipeInput;
    if (sv_i != 1) return error.InvalidRecipeInput;
    const cfg_val = doc.getPtr("config") orelse return error.InvalidRecipeInput;
    if (cfg_val.* != .object) return error.InvalidRecipeInput;
    const cfg = &cfg_val.object;
    var it = cfg.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        const value = entry.value_ptr;
        if (std.mem.eql(u8, key, "src") or std.mem.eql(u8, key, "dst")) {
            if (asStringRange(value, 1, 4096) == null) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "workdir") or std.mem.eql(u8, key, "cache_dir")) {
            return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "format_version")) {
            if (!isEnumString(value, &.{ "5.0", "6.1", "6.2", "6.3", "hi4", "qad" })) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "codebook")) {
            if (!isEnumString(value, &.{ "u24_trellis", "gauss_lm_i8", "gauss_lm" })) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "v6_profile")) {
            if (!isEnumString(value, &.{ "fast", "quality" })) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "row_table_quant")) {
            if (!isEnumString(value, &.{ "none", "int8row", "packedrow" })) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "rot_in")) {
            if (!isEnumInt(value, &.{ 128, 256, 512 })) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "rot_out")) {
            if (!isEnumInt(value, &.{ 1, 128 })) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "row_table_bits")) {
            if (!isEnumInt(value, &.{ 2, 3, 4 })) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "bits")) {
            if (value.* != .null) {
                const arr = value.asArray() orelse return error.InvalidRecipeInput;
                if (arr.len < 1 or arr.len > 4) return error.InvalidRecipeInput;
                for (arr) |item| {
                    if (!isEnumInt(&item, &.{ 2, 3, 4, 6, 8 })) return error.InvalidRecipeInput;
                }
            }
        } else if (std.mem.eql(u8, key, "calib")) {
            if (value.* != .null) {
                if (value.* == .string) {
                    if (asStringRange(value, 1, 4096) == null) return error.InvalidRecipeInput;
                } else if (value.* == .array) {
                    if (value.array.len < 1 or value.array.len > 32) return error.InvalidRecipeInput;
                    for (value.array) |item| {
                        if (asStringRange(&item, 1, 4096) == null) return error.InvalidRecipeInput;
                    }
                } else return error.InvalidRecipeInput;
            }
        } else if (std.mem.eql(u8, key, "devices")) {
            const arr = value.asArray() orelse return error.InvalidRecipeInput;
            if (arr.len < 1 or arr.len > 32) return error.InvalidRecipeInput;
            for (arr) |item| {
                const s = asStringRange(&item, 0, 32) orelse return error.InvalidRecipeInput;
                if (!isDevicePattern(s)) return error.InvalidRecipeInput;
            }
        } else if (std.mem.eql(u8, key, "target_bpw")) {
            const f = asStrictFloat(value) orelse return error.InvalidRecipeInput;
            if (!(f > 0.0)) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "smooth") or
            std.mem.eql(u8, key, "damp") or
            std.mem.eql(u8, key, "qad_lr_w") or
            std.mem.eql(u8, key, "qad_lr_p") or
            std.mem.eql(u8, key, "qad_lr_cb") or
            std.mem.eql(u8, key, "qad_lr_scale") or
            std.mem.eql(u8, key, "qad_rfs_amp") or
            std.mem.eql(u8, key, "final_lr_p") or
            std.mem.eql(u8, key, "final_lr_cb") or
            std.mem.eql(u8, key, "final_lr_cs") or
            std.mem.eql(u8, key, "final_lr_norm") or
            std.mem.eql(u8, key, "warmup"))
        {
            const f = asStrictFloat(value) orelse return error.InvalidRecipeInput;
            if (f < 0.0) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "expert_protect_frac")) {
            const f = asStrictFloat(value) orelse return error.InvalidRecipeInput;
            if (f < 0.0) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "moe_down_bpw") or std.mem.eql(u8, key, "expert_protect_bpw")) {
            if (!optionalNullOrFloat(value, 0.0, false)) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "calib_seqs") or
            std.mem.eql(u8, key, "seq_len") or
            std.mem.eql(u8, key, "qad_batch") or
            std.mem.eql(u8, key, "final_batch") or
            std.mem.eql(u8, key, "eval_seqs"))
        {
            const i = asStrictInt(value) orelse return error.InvalidRecipeInput;
            if (i < 1) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "expert_min_tokens") or
            std.mem.eql(u8, key, "max_shard_mb") or
            std.mem.eql(u8, key, "refine_passes") or
            std.mem.eql(u8, key, "qad_steps") or
            std.mem.eql(u8, key, "qad_val") or
            std.mem.eql(u8, key, "qad_kl_layers") or
            std.mem.eql(u8, key, "final_kl") or
            std.mem.eql(u8, key, "seed"))
        {
            const i = asStrictInt(value) orelse return error.InvalidRecipeInput;
            if (i < 0) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "qad_seq_len") or std.mem.eql(u8, key, "blk_k")) {
            if (!optionalNullOrIntGe(value, 0)) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "trust_remote_code") or
            std.mem.eql(u8, key, "hardlink_untouched") or
            std.mem.eql(u8, key, "act_order") or
            std.mem.eql(u8, key, "post_gptq_col_scale") or
            std.mem.eql(u8, key, "use_sensitivity") or
            std.mem.eql(u8, key, "allow_short_calib") or
            std.mem.eql(u8, key, "allow_nonproduction") or
            std.mem.eql(u8, key, "qad") or
            std.mem.eql(u8, key, "qad_model") or
            std.mem.eql(u8, key, "qad_cleanup_encoded") or
            std.mem.eql(u8, key, "qad_train_norms") or
            std.mem.eql(u8, key, "qad_rfs_norm") or
            std.mem.eql(u8, key, "verify") or
            std.mem.eql(u8, key, "qad_manifest"))
        {
            if (asStrictBool(value) == null) return error.InvalidRecipeInput;
        } else if (std.mem.eql(u8, key, "bpw_map") or
            std.mem.eql(u8, key, "eval_path") or
            std.mem.eql(u8, key, "include") or
            std.mem.eql(u8, key, "qad_layers") or
            std.mem.eql(u8, key, "v62_candidates") or
            std.mem.eql(u8, key, "encode_devices") or
            std.mem.eql(u8, key, "plain6_include") or
            std.mem.eql(u8, key, "tier6_include") or
            std.mem.eql(u8, key, "plain8_include") or
            std.mem.eql(u8, key, "row_table_include"))
        {
            if (std.mem.eql(u8, key, "eval_path")) {
                if (!optionalNullOrPath(value)) return error.InvalidRecipeInput;
            } else {
                if (!optionalNullOrString(value, 4096)) return error.InvalidRecipeInput;
            }
        } else if (std.mem.eql(u8, key, "mode") or
            std.mem.eql(u8, key, "model_dtype") or
            std.mem.eql(u8, key, "dense_dtype") or
            std.mem.eql(u8, key, "engram_quant") or
            std.mem.eql(u8, key, "moe_layout") or
            std.mem.eql(u8, key, "qad_mode") or
            std.mem.eql(u8, key, "qad_surrogate") or
            std.mem.eql(u8, key, "exclude"))
        {
            if (asStringRange(value, 0, 4096) == null) return error.InvalidRecipeInput;
        } else {
            return error.InvalidRecipeInput;
        }
    }
    if (cfg.getPtr("src") == null or cfg.getPtr("dst") == null) return error.InvalidRecipeInput;
}

pub fn validateRecipe(
    policy: *const WorkspacePolicy,
    allocator: std.mem.Allocator,
    document: *const JsonValue,
) !JsonValue {
    try validateRecipeInput(document);
    return policy.validateRecipe(allocator, document);
}

pub fn parseEvaluation(allocator: std.mem.Allocator, request: *const JsonValue) !Evaluation {
    if (request.* != .object) return error.InvalidEvaluationRequest;
    const obj = &request.object;
    var it = obj.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        const allowed = std.mem.eql(u8, key, "src") or
            std.mem.eql(u8, key, "dst") or
            std.mem.eql(u8, key, "text") or
            std.mem.eql(u8, key, "excluded") or
            std.mem.eql(u8, key, "max_kld") or
            std.mem.eql(u8, key, "max_ppl_ratio") or
            std.mem.eql(u8, key, "samples") or
            std.mem.eql(u8, key, "seq_len") or
            std.mem.eql(u8, key, "device") or
            std.mem.eql(u8, key, "dtype");
        if (!allowed) return error.InvalidEvaluationRequest;
    }
    const src_s = asStringRange(obj.getPtr("src") orelse return error.InvalidEvaluationRequest, 1, 4096) orelse return error.InvalidEvaluationRequest;
    const dst_s = asStringRange(obj.getPtr("dst") orelse return error.InvalidEvaluationRequest, 1, 4096) orelse return error.InvalidEvaluationRequest;
    const text_s = asStringRange(obj.getPtr("text") orelse return error.InvalidEvaluationRequest, 1, 4096) orelse return error.InvalidEvaluationRequest;

    var excluded = std.ArrayList([]u8).empty;
    errdefer {
        for (excluded.items) |p| allocator.free(p);
        excluded.deinit(allocator);
    }
    if (obj.getPtr("excluded")) |ex_val| {
        const arr = ex_val.asArray() orelse return error.InvalidEvaluationRequest;
        if (arr.len > 32) return error.InvalidEvaluationRequest;
        for (arr) |item| {
            const p = asStringRange(&item, 1, 4096) orelse return error.InvalidEvaluationRequest;
            try excluded.append(allocator, try allocator.dupe(u8, p));
        }
    }
    var max_kld: ?f64 = null;
    if (obj.getPtr("max_kld")) |v| {
        if (v.* != .null) {
            const f = asStrictFloat(v) orelse return error.InvalidEvaluationRequest;
            if (f < 0.0) return error.InvalidEvaluationRequest;
            max_kld = f;
        }
    }
    var max_ppl_ratio: ?f64 = null;
    if (obj.getPtr("max_ppl_ratio")) |v| {
        if (v.* != .null) {
            const f = asStrictFloat(v) orelse return error.InvalidEvaluationRequest;
            if (!(f > 0.0)) return error.InvalidEvaluationRequest;
            max_ppl_ratio = f;
        }
    }
    var samples: i64 = 8;
    if (obj.getPtr("samples")) |v| {
        const i = asStrictInt(v) orelse return error.InvalidEvaluationRequest;
        if (i < 1 or i > 4096) return error.InvalidEvaluationRequest;
        samples = i;
    }
    var seq_len: i64 = 2048;
    if (obj.getPtr("seq_len")) |v| {
        const i = asStrictInt(v) orelse return error.InvalidEvaluationRequest;
        if (i < 2 or i > 131072) return error.InvalidEvaluationRequest;
        seq_len = i;
    }
    var device: []const u8 = "cpu";
    if (obj.getPtr("device")) |v| {
        const s = asStringRange(v, 0, 32) orelse return error.InvalidEvaluationRequest;
        if (!isDevicePattern(s)) return error.InvalidEvaluationRequest;
        device = s;
    }
    var dtype: []const u8 = "float32";
    if (obj.getPtr("dtype")) |v| {
        if (!isEnumString(v, &.{ "float32", "float16", "bfloat16" })) return error.InvalidEvaluationRequest;
        dtype = v.string;
    }

    const src = try allocator.dupe(u8, src_s);
    errdefer allocator.free(src);
    const dst = try allocator.dupe(u8, dst_s);
    errdefer allocator.free(dst);
    const text = try allocator.dupe(u8, text_s);
    errdefer allocator.free(text);
    const dev = try allocator.dupe(u8, device);
    errdefer allocator.free(dev);
    const dt = try allocator.dupe(u8, dtype);
    errdefer allocator.free(dt);
    return .{
        .allocator = allocator,
        .src = src,
        .dst = dst,
        .text = text,
        .excluded = try excluded.toOwnedSlice(allocator),
        .max_kld = max_kld,
        .max_ppl_ratio = max_ppl_ratio,
        .samples = samples,
        .seq_len = seq_len,
        .device = dev,
        .dtype = dt,
    };
}

// ---------------------------------------------------------------------------
// Job handle projection
// ---------------------------------------------------------------------------

pub fn jobHandle(allocator: std.mem.Allocator, record: *const JsonValue) !JobHandle {
    if (record.* != .object) return error.InvalidJobRecord;
    const job_id_s = record.getString("job_id") orelse return error.InvalidJobRecord;
    pipeline.validateJobId(job_id_s) catch return error.InvalidJobId;
    const job_id = try allocator.dupe(u8, job_id_s);
    errdefer allocator.free(job_id);
    const state_s = record.getString("state") orelse return error.InvalidJobRecord;
    const state = JobState.parse(state_s) catch return error.InvalidJobState;
    const operation_s = record.getString("operation") orelse return error.InvalidJobRecord;
    const operation = Operation.parse(operation_s) catch return error.InvalidOperation;
    const created_at = record.getFloat("created_at") orelse return error.InvalidJobRecord;
    const updated_at = record.getFloat("updated_at") orelse return error.InvalidJobRecord;
    const digest_s = record.getString("request_digest") orelse return error.InvalidJobRecord;
    const request_digest = try allocator.dupe(u8, digest_s);
    errdefer allocator.free(request_digest);

    var cancellation: ?CancellationState = null;
    if (record.get("cancellation")) |c_val| {
        if (c_val.* != .null) {
            const c_s = c_val.asString() orelse return error.InvalidJobRecord;
            cancellation = CancellationState.parse(c_s) catch return error.InvalidCancellationState;
        }
    } else if (record.get("cancel_requested_at")) |cr| {
        if (cr.* != .null) {
            cancellation = if (state == .cancelled)
                .cancelled
            else if (state == .succeeded or state == .failed or state == .interrupted)
                .already_finished
            else
                .requested;
        }
    }
    if (cancellation == null) {
        if (record.get("cancel_requested_at")) |cr| {
            if (cr.* != .null) {
                cancellation = if (state == .cancelled)
                    .cancelled
                else if (state == .succeeded or state == .failed or state == .interrupted)
                    .already_finished
                else
                    .requested;
            }
        }
    }

    const null_val: JsonValue = .null;
    const result_src: *const JsonValue = record.get("result") orelse &null_val;
    var result = try compactJson(allocator, result_src);
    errdefer result.deinit(allocator);
    const error_src: *const JsonValue = record.get("error") orelse &null_val;
    var error_val = try compactJson(allocator, error_src);
    errdefer error_val.deinit(allocator);

    const refs = try allocator.alloc(ResourceReference, 3);
    var filled: usize = 0;
    errdefer {
        for (refs[0..filled]) |*r| r.deinit(allocator);
        allocator.free(refs);
    }
    const names = [_][]const u8{ "status", "events", "log" };
    for (names) |name| {
        refs[filled] = try makeResourceReference(allocator, name, "", job_id);
        filled += 1;
    }
    return .{
        .allocator = allocator,
        .job_id = job_id,
        .state = state,
        .operation = operation,
        .created_at = created_at,
        .updated_at = updated_at,
        .request_digest = request_digest,
        .cancellation = cancellation,
        .result = result,
        .error_value = error_val,
        .resources = refs,
    };
}

pub fn jobHandleJson(allocator: std.mem.Allocator, record: *const JsonValue) !JsonValue {
    var handle = try jobHandle(allocator, record);
    defer handle.deinit();
    return handle.toJson(allocator);
}

// ---------------------------------------------------------------------------
// Task projection and task registry adapter
// ---------------------------------------------------------------------------

fn formatIsoTimestamp(allocator: std.mem.Allocator, seconds: f64) ![]u8 {
    if (!std.math.isFinite(seconds) or seconds < 0.0) return error.InvalidTimestamp;
    const total_us: i64 = @intFromFloat(@round(seconds * 1_000_000.0));
    const secs = @divFloor(total_us, 1_000_000);
    const micros = @mod(total_us, 1_000_000);
    const days = @divFloor(secs, 86400);
    const rem = @mod(secs, 86400);
    const hour = @divFloor(rem, 3600);
    const minute = @divFloor(@mod(rem, 3600), 60);
    const second = @mod(rem, 60);

    const z = days + 719468;
    const era = @divFloor(z, 146097);
    const doe = z - era * 146097;
    const yoe = @divFloor(doe - @divFloor(doe, 1460) + @divFloor(doe, 36524) - @divFloor(doe, 146096), 365);
    const y = yoe + era * 400;
    const doy = doe - (365 * yoe + @divFloor(yoe, 4) - @divFloor(yoe, 100));
    const mp = @divFloor(5 * doy + 2, 153);
    const d = doy - @divFloor(153 * mp + 2, 5) + 1;
    const m = if (mp < 10) mp + 3 else mp - 9;
    const year = y + (if (m <= 2) @as(i64, 1) else @as(i64, 0));
    if (micros == 0) {
        return std.fmt.allocPrint(allocator, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}+00:00", .{
            year, m, d, hour, minute, second,
        });
    }
    return std.fmt.allocPrint(allocator, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}.{d:0>6}+00:00", .{
        year, m, d, hour, minute, second, micros,
    });
}

pub fn taskFields(allocator: std.mem.Allocator, record: *const JsonValue) !Task {
    if (record.* != .object) return error.InvalidJobRecord;
    const state = record.getString("state") orelse return error.InvalidJobRecord;
    const task_status: TaskStatus = if (std.mem.eql(u8, state, "queued") or std.mem.eql(u8, state, "running") or std.mem.eql(u8, state, "cancelling"))
        .working
    else if (std.mem.eql(u8, state, "succeeded") or std.mem.eql(u8, state, "failed") or std.mem.eql(u8, state, "interrupted"))
        .completed
    else if (std.mem.eql(u8, state, "cancelled"))
        .cancelled
    else
        return error.UnknownTaskState;

    const job_id_s = record.getString("job_id") orelse return error.InvalidJobRecord;
    const created_at = record.getFloat("created_at") orelse return error.InvalidJobRecord;
    const updated_at = record.getFloat("updated_at") orelse return error.InvalidJobRecord;
    const task_id = try allocator.dupe(u8, job_id_s);
    errdefer allocator.free(task_id);
    const status_message = if (std.mem.eql(u8, state, "cancelling"))
        try allocator.dupe(u8, "Cancellation requested; waiting for worker exit.")
    else
        try std.fmt.allocPrint(allocator, "Job {s}.", .{state});
    errdefer allocator.free(status_message);
    const created = try formatIsoTimestamp(allocator, created_at);
    errdefer allocator.free(created);
    const updated = try formatIsoTimestamp(allocator, updated_at);
    errdefer allocator.free(updated);
    return .{
        .allocator = allocator,
        .task_id = task_id,
        .status = task_status,
        .status_message = status_message,
        .created_at = created,
        .last_updated_at = updated,
        .ttl_ms = null,
        .poll_interval_ms = 1000,
    };
}

pub fn terminalResult(allocator: std.mem.Allocator, record: *const JsonValue) !JsonValue {
    var handle = try jobHandle(allocator, record);
    defer handle.deinit();
    const is_error = handle.state == .failed or handle.state == .interrupted;
    var handle_json = try handle.toJson(allocator);
    defer handle_json.deinit(allocator);
    const text = try pipeline.jsonToCompactAlloc(allocator, &handle_json);
    defer allocator.free(text);

    var obj = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = obj };
        tmp.deinit(allocator);
    }
    try pipeline.jsonObjectPutString(allocator, &obj, "resultType", "complete");
    var item_obj = JsonObject.empty;
    errdefer {
        var tmp = JsonValue{ .object = item_obj };
        tmp.deinit(allocator);
    }
    try pipeline.jsonObjectPutString(allocator, &item_obj, "type", "text");
    try pipeline.jsonObjectPutString(allocator, &item_obj, "text", text);
    const item_arr = try allocator.alloc(JsonValue, 1);
    item_arr[0] = .{ .object = item_obj };
    item_obj = JsonObject.empty;
    try pipeline.jsonObjectPut(allocator, &obj, "content", .{ .array = item_arr });
    try pipeline.jsonObjectPut(allocator, &obj, "structuredContent", try pipeline.cloneJson(allocator, &handle_json));
    try pipeline.jsonObjectPut(allocator, &obj, "isError", .{ .boolean = is_error });
    return .{ .object = obj };
}

pub const TaskClientContext = struct {
    protocol_version: []const u8 = PROTOCOL_VERSION,
    tasks_extension: bool = false,
};

pub const TaskOutcome = union(enum) {
    ok: JsonValue,
    err: JsonRpcError,
};

pub const ToolIntercept = union(enum) {
    ordinary,
    task: JsonValue,
    err: JsonRpcError,
};

pub const JobTasks = struct {
    jobs: *JobStore,

    pub fn requireExtension(_: *const JobTasks, ctx: TaskClientContext) !void {
        if (!ctx.tasks_extension) return error.MissingRequiredClientCapability;
    }

    fn getInternal(self: *JobTasks, allocator: std.mem.Allocator, task_id: []const u8) !JsonValue {
        var record = try self.jobs.status(allocator, task_id, 0, 1);
        defer record.deinit(allocator);
        var task = try taskFields(allocator, &record);
        defer task.deinit();
        if (task.status == .completed) {
            task.result = try terminalResult(allocator, &record);
        }
        return try task.toWire(allocator, false);
    }

    pub fn get(
        self: *JobTasks,
        allocator: std.mem.Allocator,
        ctx: TaskClientContext,
        task_id: []const u8,
    ) !TaskOutcome {
        self.requireExtension(ctx) catch |err| return .{ .err = taskErrorFromError(err) };
        const wire = self.getInternal(allocator, task_id) catch |err| return .{ .err = taskErrorFromError(err) };
        return .{ .ok = wire };
    }

    pub fn cancel(
        self: *JobTasks,
        allocator: std.mem.Allocator,
        ctx: TaskClientContext,
        task_id: []const u8,
    ) !TaskOutcome {
        self.requireExtension(ctx) catch |err| return .{ .err = taskErrorFromError(err) };
        var record = self.jobs.cancel(allocator, task_id) catch |err| return .{ .err = taskErrorFromError(err) };
        record.deinit(allocator);
        var obj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = obj };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPutString(allocator, &obj, "resultType", "complete");
        return .{ .ok = .{ .object = obj } };
    }

    pub fn update(
        self: *JobTasks,
        allocator: std.mem.Allocator,
        ctx: TaskClientContext,
        task_id: []const u8,
        input_responses: ?*const JsonValue,
    ) !TaskOutcome {
        self.requireExtension(ctx) catch |err| return .{ .err = taskErrorFromError(err) };
        if (input_responses) |ir| {
            if (ir.* != .object) return .{ .err = .{ .code = INVALID_PARAMS, .message = "Invalid task update parameters" } };
        }
        var record = self.jobs.status(allocator, task_id, 0, 1) catch |err| return .{ .err = taskErrorFromError(err) };
        record.deinit(allocator);
        var obj = JsonObject.empty;
        errdefer {
            var tmp = JsonValue{ .object = obj };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPutString(allocator, &obj, "resultType", "complete");
        return .{ .ok = .{ .object = obj } };
    }

    /// List task details for every durable job in this registry, ordered by ID.
    pub fn list(self: *JobTasks, allocator: std.mem.Allocator) !JsonValue {
        const names = try pipeline.listDirAlloc(allocator, self.jobs.io, self.jobs.root);
        defer pipeline.freeNameList(allocator, names);
        var ids = std.ArrayList([]const u8).empty;
        defer ids.deinit(allocator);
        for (names) |name| {
            pipeline.validateJobId(name) catch continue;
            try ids.append(allocator, name);
        }
        std.mem.sort([]const u8, ids.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);
        var arr = try allocator.alloc(JsonValue, ids.items.len);
        var filled: usize = 0;
        errdefer {
            for (arr[0..filled]) |*item| item.deinit(allocator);
            allocator.free(arr);
        }
        for (ids.items) |task_id| {
            arr[filled] = self.getInternal(allocator, task_id) catch continue;
            filled += 1;
        }
        if (filled != arr.len) {
            arr = try allocator.realloc(arr, filled);
        }
        return .{ .array = arr };
    }

    pub fn interceptToolCall(
        self: *JobTasks,
        allocator: std.mem.Allocator,
        ctx: TaskClientContext,
        tool_name: []const u8,
        ordinary_structured: *const JsonValue,
    ) !ToolIntercept {
        if (!isTaskTool(tool_name)) return .ordinary;
        if (!std.mem.eql(u8, ctx.protocol_version, PROTOCOL_VERSION)) return .ordinary;
        if (!ctx.tasks_extension) return .ordinary;
        if (ordinary_structured.* != .object) return .ordinary;
        const job_id = ordinary_structured.getString("job_id") orelse return .ordinary;
        var record = self.jobs.status(allocator, job_id, 0, 1) catch |err| return .{ .err = taskErrorFromError(err) };
        defer record.deinit(allocator);
        var task = taskFields(allocator, &record) catch |err| return .{ .err = taskErrorFromError(err) };
        defer task.deinit();
        return .{ .task = try task.toWire(allocator, true) };
    }
};

// ---------------------------------------------------------------------------
// MCP tool/resource dispatch
// ---------------------------------------------------------------------------

pub const ToolOutcome = union(enum) {
    ok: JsonValue,
    err: ToolError,
};

pub const ServerOptions = struct {
    enable_tasks: bool = false,
    resolve_options: ResolveOptions = .{},
};

pub const JobResourceKind = enum { status, events, log };

pub const ResourceRoute = union(enum) {
    job: struct {
        job_id: []const u8,
        kind: JobResourceKind,
        cursor: i64 = 0,
        limit: i64 = 1,
    },
    artifact: struct {
        artifact_id: []const u8,
        kind: []const u8,
        cursor: i64 = 0,
        limit: i64 = MAX_PAGE_BYTES,
    },
};

fn parseDecimalNonNegative(s: []const u8) !i64 {
    if (s.len == 0) return error.InvalidResource;
    for (s) |c| {
        if (c < '0' or c > '9') return error.InvalidResource;
    }
    const u = std.fmt.parseInt(u64, s, 10) catch return error.InvalidResource;
    if (u > @as(u64, @intCast(MAX_CURSOR))) return error.InvalidPageBounds;
    return @intCast(u);
}

fn parsePageQuery(query: []const u8, cursor: *i64, limit: *i64) !void {
    if (query.len == 0) return;
    var pairs = std.mem.splitScalar(u8, query, '&');
    while (pairs.next()) |pair| {
        if (pair.len == 0) return error.InvalidResource;
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse return error.InvalidResource;
        if (eq == 0) return error.InvalidResource;
        const key = pair[0..eq];
        const value = pair[eq + 1 ..];
        if (std.mem.eql(u8, key, "cursor")) {
            cursor.* = try parseDecimalNonNegative(value);
        } else if (std.mem.eql(u8, key, "limit")) {
            limit.* = try parseDecimalNonNegative(value);
        } else {
            return error.InvalidResource;
        }
    }
}

pub fn parseResourceUri(uri: []const u8) !ResourceRoute {
    if (std.mem.indexOfScalar(u8, uri, '%') != null) return error.InvalidResource;
    const qpos = std.mem.indexOfScalar(u8, uri, '?');
    const path_part = if (qpos) |q| uri[0..q] else uri;
    const query_part: ?[]const u8 = if (qpos) |q| uri[q + 1 ..] else null;
    if (std.mem.startsWith(u8, path_part, "hi2://jobs/")) {
        const rest = path_part["hi2://jobs/".len..];
        var it = std.mem.splitScalar(u8, rest, '/');
        const job_id = it.next() orelse return error.InvalidResource;
        const leaf = it.next() orelse return error.InvalidResource;
        if (it.next() != null) return error.InvalidResource;
        if (job_id.len == 0 or leaf.len == 0) return error.InvalidResource;
        pipeline.validateJobId(job_id) catch return error.InvalidResource;
        const kind: JobResourceKind = if (std.mem.eql(u8, leaf, "status"))
            .status
        else if (std.mem.eql(u8, leaf, "events"))
            .events
        else if (std.mem.eql(u8, leaf, "log"))
            .log
        else
            return error.InvalidResource;
        if (kind == .status and query_part != null) return error.InvalidResource;
        var cursor: i64 = 0;
        var limit: i64 = if (kind == .events) MAX_EVENTS_PER_PAGE else MAX_PAGE_BYTES;
        if (query_part) |qp| try parsePageQuery(qp, &cursor, &limit);
        if (kind != .status) {
            try pageBounds(cursor, limit, if (kind == .events) MAX_EVENTS_PER_PAGE else MAX_PAGE_BYTES);
        }
        return .{ .job = .{
            .job_id = job_id,
            .kind = kind,
            .cursor = cursor,
            .limit = limit,
        } };
    }
    if (std.mem.startsWith(u8, path_part, "hi2://artifacts/")) {
        const rest = path_part["hi2://artifacts/".len..];
        var it = std.mem.splitScalar(u8, rest, '/');
        const artifact_id = it.next() orelse return error.InvalidResource;
        const kind = it.next() orelse return error.InvalidResource;
        if (it.next() != null) return error.InvalidResource;
        if (!isArtifactId(artifact_id)) return error.InvalidResource;
        if (!artifactKindName(kind) and !std.mem.eql(u8, kind, "support")) return error.InvalidResource;
        var cursor: i64 = 0;
        var limit: i64 = MAX_PAGE_BYTES;
        if (query_part) |qp| try parsePageQuery(qp, &cursor, &limit);
        try pageBounds(cursor, limit, MAX_PAGE_BYTES);
        return .{ .artifact = .{
            .artifact_id = artifact_id,
            .kind = kind,
            .cursor = cursor,
            .limit = limit,
        } };
    }
    return error.InvalidResource;
}

fn validateArgsObject(args: *const JsonValue, allowed: []const []const u8) !*const JsonObject {
    if (args.* != .object) return error.InvalidToolArguments;
    var it = args.object.iterator();
    while (it.next()) |entry| {
        var ok = false;
        for (allowed) |name| {
            if (std.mem.eql(u8, entry.key_ptr.*, name)) {
                ok = true;
                break;
            }
        }
        if (!ok) return error.InvalidToolArguments;
    }
    return &args.object;
}

fn requireArgString(obj: *const JsonObject, key: []const u8, min_cp: usize, max_cp: usize) ![]const u8 {
    const value = obj.getPtr(key) orelse return error.InvalidToolArguments;
    return asStringRange(value, min_cp, max_cp) orelse return error.InvalidToolArguments;
}

fn requireIdempotencyKey(obj: *const JsonObject) ![]const u8 {
    return requireArgString(obj, "idempotency_key", 1, 512);
}

fn requireJobIdArg(obj: *const JsonObject) ![]const u8 {
    const s = try requireArgString(obj, "job_id", 1, 64);
    pipeline.validateJobId(s) catch return error.InvalidToolArguments;
    return s;
}

fn resolveArtifactFileParent(policy: *const WorkspacePolicy, allocator: std.mem.Allocator, io: std.Io, dst: []const u8) !void {
    const manifest_path = try pipeline.pathJoin(allocator, dst, "hi2_run.json");
    defer allocator.free(manifest_path);
    const st = try pipeline.statPath(allocator, io, manifest_path, true);
    if (st == null) return;
    const checked = try policy.resolveArtifact(allocator, manifest_path);
    defer allocator.free(checked);
    const bytes = pipeline.readFileAlloc(io, allocator, checked, MAX_METADATA_BYTES + 1) catch |err| switch (err) {
        error.StreamTooLong => return error.InvalidToolArguments,
        else => return err,
    };
    defer allocator.free(bytes);
    var manifest = pipeline.parseJson(allocator, bytes) catch return error.InvalidToolArguments;
    defer manifest.deinit(allocator);
    if (manifest != .object) return error.InvalidToolArguments;
    const calib = manifest.get("calibration") orelse return;
    if (calib.* == .null) return;
    if (calib.* != .object) return error.InvalidToolArguments;
    const paths = calib.get("paths") orelse return;
    if (paths.* == .null) return;
    if (paths.* != .array) return error.InvalidToolArguments;
    for (paths.array) |item| {
        if (item != .object) return error.InvalidToolArguments;
        const p_val = item.get("path") orelse return error.InvalidToolArguments;
        const p = p_val.asString() orelse return error.InvalidToolArguments;
        const resolved = try policy.resolveCalibration(allocator, p);
        allocator.free(resolved);
    }
}

pub fn dispatchJob(
    _: ?*anyopaque,
    allocator: std.mem.Allocator,
    io: std.Io,
    _: *JobStore,
    _: []const u8,
    operation: []const u8,
    request: *const JsonValue,
    progress: *Progress,
) anyerror!JsonValue {
    if (!std.mem.eql(u8, operation, "quantize")) return error.UnsupportedOperation;
    var rc = try pipeline.configFromDict(allocator, request, null);
    defer rc.deinit();
    return pipeline.executeRun(allocator, io, &rc, pipeline.quantizeRunBackend(), progress, .{});
}

pub fn jobDispatcher() pipeline.JobDispatcher {
    return .{ .dispatch = dispatchJob };
}

const QuantizeWorkerContext = struct {
    io: std.Io,
    jobs: *JobStore,
    job_id: []u8,
};

fn quantizeWorkerMain(ctx: *QuantizeWorkerContext) void {
    const alloc = std.heap.page_allocator;
    defer {
        alloc.free(ctx.job_id);
        alloc.destroy(ctx);
    }
    while (true) {
        const code = pipeline.superviseJob(
            ctx.jobs,
            alloc,
            ctx.io,
            ctx.job_id,
            jobDispatcher(),
            .{
                .lease_poll_limit = std.math.maxInt(usize),
                .lease_poll_sleep_ms = 100,
                .lock_poll_limit = 200,
                .lock_poll_sleep_ms = 10,
            },
        ) catch |err| {
            ctx.jobs.failQueued(
                alloc,
                ctx.job_id,
                @errorName(err),
                "quantize worker failed before starting",
            ) catch {};
            return;
        };
        if (code == 0) return;
        // Another supervisor may own the job, or a status reconciliation may
        // briefly hold supervisor.lock. Retry only when no active supervisor
        // has published a heartbeat; otherwise the existing worker owns it.
        var record = ctx.jobs.status(alloc, ctx.job_id, 0, 1) catch |err| switch (err) {
            error.UnknownJob => return,
            else => {
                ctx.io.sleep(std.Io.Duration.fromMilliseconds(10), .awake) catch {};
                continue;
            },
        };
        defer record.deinit(alloc);
        const state = record.getString("state") orelse "";
        if (pipeline.isTerminalState(state)) return;
        var active_supervisor = false;
        if (record.get("ownership")) |ownership| {
            const sup_owned = ownership.getBool("supervisor") orelse false;
            const stale = ownership.getBool("heartbeat_stale") orelse false;
            if (sup_owned and !stale) {
                if (ownership.get("supervisor_heartbeat")) |hb| {
                    if (!hb.isNull()) active_supervisor = true;
                }
            }
        }
        if (active_supervisor) return;
        ctx.io.sleep(std.Io.Duration.fromMilliseconds(10), .awake) catch {};
    }
}

pub fn startQuantizeWorker(jobs: *JobStore, io: std.Io, job_id: []const u8) !void {
    const alloc = std.heap.page_allocator;
    const job_copy = try alloc.dupe(u8, job_id);
    const ctx = alloc.create(QuantizeWorkerContext) catch |err| {
        alloc.free(job_copy);
        return err;
    };
    ctx.* = .{
        .io = io,
        .jobs = jobs,
        .job_id = job_copy,
    };
    const thread = std.Thread.spawn(.{}, quantizeWorkerMain, .{ctx}) catch |err| {
        alloc.free(job_copy);
        alloc.destroy(ctx);
        _ = pipeline.superviseJob(
            jobs,
            alloc,
            io,
            job_id,
            jobDispatcher(),
            .{
                .lease_poll_limit = std.math.maxInt(usize),
                .lease_poll_sleep_ms = 100,
                .lock_poll_limit = 200,
                .lock_poll_sleep_ms = 10,
            },
        ) catch |supervise_err| {
            jobs.failQueued(
                alloc,
                job_id,
                @errorName(supervise_err),
                "worker spawn failed; synchronous supervision failed",
            ) catch {};
            return err;
        };
        return;
    };
    thread.detach();
}

pub const McpServer = struct {
    io: std.Io,
    policy: *const WorkspacePolicy,
    jobs: *JobStore,
    enable_tasks: bool = false,
    resolve_options: ResolveOptions = .{},

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        policy: *const WorkspacePolicy,
        jobs: *JobStore,
        options: ServerOptions,
    ) !McpServer {
        const job_root = try pipeline.pathJoin(allocator, policy.state_root, "jobs");
        defer allocator.free(job_root);
        if (!std.mem.eql(u8, job_root, jobs.root)) return error.InvalidJobRoot;
        const st = pipeline.statPath(allocator, io, job_root, false) catch return error.InvalidJobRoot;
        const info = st orelse return error.InvalidJobRoot;
        if (info.kind != .dir or info.uid != pipeline.currentUid() or (info.mode & 0o777) != 0o700) {
            return error.InvalidJobRoot;
        }
        var server = McpServer{
            .io = io,
            .policy = policy,
            .jobs = jobs,
            .enable_tasks = options.enable_tasks,
            .resolve_options = options.resolve_options,
        };
        try server.recoverQueuedQuantizeJobs(allocator);
        return server;
    }

    fn recoverQueuedQuantizeJobs(self: *McpServer, allocator: std.mem.Allocator) !void {
        const ids = try self.jobs.queuedJobIds(allocator, "quantize");
        defer {
            for (ids) |id| allocator.free(id);
            allocator.free(ids);
        }
        for (ids) |id| {
            try startQuantizeWorker(self.jobs, self.io, id);
        }
    }

    pub fn tools(_: *const McpServer) []const Tool {
        return &TOOLS;
    }

    pub fn resolveTool(_: *const McpServer, name: []const u8) ?Tool {
        return findTool(name);
    }

    pub fn enabledExtensions(self: *const McpServer) []const []const u8 {
        return if (self.enable_tasks) &[_][]const u8{EXTENSION_ID} else &.{};
    }

    pub fn tasks(self: *McpServer) JobTasks {
        return .{ .jobs = self.jobs };
    }

    pub fn taskExtension(self: *McpServer) ?JobTasks {
        if (!self.enable_tasks) return null;
        return .{ .jobs = self.jobs };
    }

    pub fn callTool(
        self: *McpServer,
        allocator: std.mem.Allocator,
        name: []const u8,
        arguments: *const JsonValue,
    ) ToolOutcome {
        const tool = findTool(name) orelse return .{ .err = .{
            .code = "unknown_tool",
            .message = "unknown_tool: no such hi2 tool",
        } };
        const result = self.dispatchTool(allocator, tool, arguments) catch |err| {
            return .{ .err = toolErrorFromError(err) };
        };
        return .{ .ok = result };
    }

    fn dispatchTool(self: *McpServer, allocator: std.mem.Allocator, tool: Tool, arguments: *const JsonValue) !JsonValue {
        return switch (tool) {
            .hi2_inspect => self.toolInspect(allocator, arguments),
            .hi2_plan => self.toolPlan(allocator, arguments),
            .hi2_quantize => self.toolQuantize(allocator, arguments),
            .hi2_qad => self.toolQad(allocator, arguments),
            .hi2_evaluate => self.toolEvaluate(allocator, arguments),
            .hi2_status => self.toolStatus(allocator, arguments),
            .hi2_cancel => self.toolCancel(allocator, arguments),
            .hi2_validate => self.toolValidate(allocator, arguments),
            .hi2_portable => self.toolPortable(allocator, arguments),
        };
    }

    fn toolInspect(self: *McpServer, allocator: std.mem.Allocator, arguments: *const JsonValue) !JsonValue {
        const obj = try validateArgsObject(arguments, &.{ "path", "kind" });
        const path = try requireArgString(obj, "path", 1, 4096);
        var kind: []const u8 = "model";
        if (obj.getPtr("kind")) |kv| {
            const s = asStringRange(kv, 0, 4096) orelse return error.InvalidToolArguments;
            if (!std.mem.eql(u8, s, "model") and !std.mem.eql(u8, s, "artifact")) return error.InvalidToolArguments;
            kind = s;
        }
        const resolved = if (std.mem.eql(u8, kind, "model"))
            try self.policy.resolveModel(allocator, path)
        else
            try self.policy.resolveArtifact(allocator, path);
        defer allocator.free(resolved);
        var facts = try inspectModel(allocator, self.io, resolved);
        defer facts.deinit(allocator);
        const identifier = try self.policy.register(allocator, kind, resolved);
        defer allocator.free(identifier);
        if (facts == .object) objectRemove(allocator, &facts.object, "path");
        var summary = try compactJson(allocator, &facts);
        var summary_owned = true;
        errdefer if (summary_owned) summary.deinit(allocator);
        const refs: []ResourceReference = if (std.mem.eql(u8, kind, "artifact"))
            try artifactReferences(allocator, self.io, identifier, resolved)
        else
            try allocator.alloc(ResourceReference, 0);
        var refs_owned = true;
        errdefer if (refs_owned) freeResourceReferences(allocator, refs);
        const resource_id = try allocator.dupe(u8, identifier);
        var id_owned = true;
        errdefer if (id_owned) allocator.free(resource_id);
        const kind_copy = try allocator.dupe(u8, kind);
        var kind_owned = true;
        errdefer if (kind_owned) allocator.free(kind_copy);
        var inspection = Inspection{
            .allocator = allocator,
            .resource_id = resource_id,
            .kind = kind_copy,
            .summary = summary,
            .resources = refs,
        };
        summary_owned = false;
        refs_owned = false;
        id_owned = false;
        kind_owned = false;
        defer inspection.deinit();
        return inspection.toJson(allocator);
    }

    fn toolPlan(self: *McpServer, allocator: std.mem.Allocator, arguments: *const JsonValue) !JsonValue {
        const obj = try validateArgsObject(arguments, &.{"recipe"});
        const recipe = obj.getPtr("recipe") orelse return error.InvalidToolArguments;
        var normalized = try validateRecipe(self.policy, allocator, recipe);
        defer normalized.deinit(allocator);
        var rc = try configFromDict(allocator, &normalized, null);
        defer rc.deinit();
        var planned = try planRun(allocator, self.io, &rc, self.resolve_options);
        defer planned.deinit(allocator);

        var output_ids = std.ArrayList([]u8).empty;
        defer {
            for (output_ids.items) |id| allocator.free(id);
            output_ids.deinit(allocator);
        }
        if (planned.get("outputs")) |outputs| {
            if (outputs.* == .array) {
                for (outputs.array) |item| {
                    const p = item.asString() orelse continue;
                    const resolved_out = try self.policy.resolveOutput(allocator, p);
                    defer allocator.free(resolved_out);
                    const id = try self.policy.register(allocator, "output", resolved_out);
                    try output_ids.append(allocator, id);
                }
            }
        }
        const selected_keys = [_][]const u8{
            "phases", "format_version", "codebook", "rounding", "target_bpw",
            "bits", "qad", "devices", "layers", "native_runtime", "resource_estimates",
        };
        var selected = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = selected };
            tmp.deinit(allocator);
        }
        for (selected_keys) |key| {
            if (planned.getPtr(key)) |v| {
                try pipeline.jsonObjectPut(allocator, &selected, key, try pipeline.cloneJson(allocator, v));
            }
        }
        var selected_val = JsonValue{ .object = selected };
        var summary = try compactJson(allocator, &selected_val);
        var summary_owned = true;
        defer if (summary_owned) summary.deinit(allocator);
        const ids_owned = try output_ids.toOwnedSlice(allocator);
        var plan_summary = PlanSummary{
            .allocator = allocator,
            .summary = summary,
            .output_ids = ids_owned,
        };
        summary_owned = false;
        defer plan_summary.deinit();
        return plan_summary.toJson(allocator);
    }

    fn submitJob(
        self: *McpServer,
        allocator: std.mem.Allocator,
        operation: []const u8,
        request: *const JsonValue,
        idempotency_key: []const u8,
    ) !JsonValue {
        var record = try self.jobs.submit(allocator, operation, request, idempotency_key);
        defer record.deinit(allocator);
        return jobHandleJson(allocator, &record);
    }

    fn toolQuantize(self: *McpServer, allocator: std.mem.Allocator, arguments: *const JsonValue) !JsonValue {
        const obj = try validateArgsObject(arguments, &.{ "recipe", "idempotency_key" });
        const recipe = obj.getPtr("recipe") orelse return error.InvalidToolArguments;
        const key = try requireIdempotencyKey(obj);
        var normalized = try validateRecipe(self.policy, allocator, recipe);
        defer normalized.deinit(allocator);
        var handle = try self.submitJob(allocator, "quantize", &normalized, key);
        errdefer handle.deinit(allocator);
        const job_id = handle.getString("job_id") orelse return error.InvalidJobRecord;
        const state = handle.getString("state") orelse "";
        if (std.mem.eql(u8, state, "queued") or
            std.mem.eql(u8, state, "running") or
            std.mem.eql(u8, state, "cancelling"))
        {
            try startQuantizeWorker(self.jobs, self.io, job_id);
        }
        return handle;
    }

    fn toolQad(self: *McpServer, allocator: std.mem.Allocator, arguments: *const JsonValue) !JsonValue {
        const obj = try validateArgsObject(arguments, &.{ "recipe", "idempotency_key" });
        const recipe = obj.getPtr("recipe") orelse return error.InvalidToolArguments;
        const key = try requireIdempotencyKey(obj);
        var recipe_copy = try pipeline.cloneJson(allocator, recipe);
        defer recipe_copy.deinit(allocator);
        if (recipe_copy != .object) return error.InvalidToolArguments;
        const cfg = recipe_copy.object.getPtr("config") orelse return error.InvalidToolArguments;
        if (cfg.* != .object) return error.InvalidToolArguments;
        if (cfg.object.getPtr("format_version") == null) {
            try pipeline.jsonObjectPutString(allocator, &cfg.object, "format_version", "qad");
        } else {
            const fv = cfg.object.getPtr("format_version").?;
            const is_qad_fmt = if (fv.asString()) |s| std.mem.eql(u8, s, "qad") else false;
            var is_qad_model = false;
            if (cfg.object.getPtr("qad_model")) |qm| is_qad_model = qm.asBool() orelse false;
            if (!is_qad_fmt and !is_qad_model) return error.InvalidRecipeInput;
        }
        var normalized = try validateRecipe(self.policy, allocator, &recipe_copy);
        defer normalized.deinit(allocator);
        var handle = try self.submitJob(allocator, "quantize", &normalized, key);
        errdefer handle.deinit(allocator);
        const job_id = handle.getString("job_id") orelse return error.InvalidJobRecord;
        const state = handle.getString("state") orelse "";
        if (std.mem.eql(u8, state, "queued") or
            std.mem.eql(u8, state, "running") or
            std.mem.eql(u8, state, "cancelling"))
        {
            try startQuantizeWorker(self.jobs, self.io, job_id);
        }
        return handle;
    }

    fn toolEvaluate(self: *McpServer, allocator: std.mem.Allocator, arguments: *const JsonValue) !JsonValue {
        const obj = try validateArgsObject(arguments, &.{ "request", "idempotency_key" });
        const request = obj.getPtr("request") orelse return error.InvalidToolArguments;
        const key = try requireIdempotencyKey(obj);
        var evaluation = try parseEvaluation(allocator, request);
        defer evaluation.deinit();
        const resolved_src = try self.policy.resolveModel(allocator, evaluation.src);
        defer allocator.free(resolved_src);
        const resolved_dst = try self.policy.resolveArtifact(allocator, evaluation.dst);
        defer allocator.free(resolved_dst);
        const resolved_text = try self.policy.resolveCalibration(allocator, evaluation.text);
        defer allocator.free(resolved_text);
        var resolved_excluded = try allocator.alloc([]u8, evaluation.excluded.len);
        var ex_filled: usize = 0;
        defer {
            for (resolved_excluded[0..ex_filled]) |p| allocator.free(p);
            allocator.free(resolved_excluded);
        }
        for (evaluation.excluded) |p| {
            resolved_excluded[ex_filled] = try self.policy.resolveCalibration(allocator, p);
            ex_filled += 1;
        }
        try resolveArtifactFileParent(self.policy, allocator, self.io, resolved_dst);

        var values = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = values };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPutString(allocator, &values, "src", resolved_src);
        try pipeline.jsonObjectPutString(allocator, &values, "dst", resolved_dst);
        try pipeline.jsonObjectPutString(allocator, &values, "text", resolved_text);
        {
            const ex_arr = try allocator.alloc(JsonValue, resolved_excluded.len);
            var arr_filled: usize = 0;
            errdefer {
                for (ex_arr[0..arr_filled]) |*item| item.deinit(allocator);
                allocator.free(ex_arr);
            }
            for (resolved_excluded) |p| {
                ex_arr[arr_filled] = try pipeline.jsonString(allocator, p);
                arr_filled += 1;
            }
            try pipeline.jsonObjectPut(allocator, &values, "excluded", .{ .array = ex_arr });
        }
        if (evaluation.max_kld) |v| {
            try pipeline.jsonObjectPut(allocator, &values, "max_kld", .{ .float = v });
        } else try pipeline.jsonObjectPut(allocator, &values, "max_kld", .null);
        if (evaluation.max_ppl_ratio) |v| {
            try pipeline.jsonObjectPut(allocator, &values, "max_ppl_ratio", .{ .float = v });
        } else try pipeline.jsonObjectPut(allocator, &values, "max_ppl_ratio", .null);
        try pipeline.jsonObjectPut(allocator, &values, "samples", .{ .integer = evaluation.samples });
        try pipeline.jsonObjectPut(allocator, &values, "seq_len", .{ .integer = evaluation.seq_len });
        try pipeline.jsonObjectPutString(allocator, &values, "device", evaluation.device);
        try pipeline.jsonObjectPutString(allocator, &values, "dtype", evaluation.dtype);
        var values_val = JsonValue{ .object = values };
        const out = try self.submitJob(allocator, "quality", &values_val, key);
        return out;
    }

    fn toolStatus(self: *McpServer, allocator: std.mem.Allocator, arguments: *const JsonValue) !JsonValue {
        const obj = try validateArgsObject(arguments, &.{"job_id"});
        const job_id = try requireJobIdArg(obj);
        var record = try self.jobs.status(allocator, job_id, 0, 1);
        defer record.deinit(allocator);
        return jobHandleJson(allocator, &record);
    }

    fn toolCancel(self: *McpServer, allocator: std.mem.Allocator, arguments: *const JsonValue) !JsonValue {
        const obj = try validateArgsObject(arguments, &.{"job_id"});
        const job_id = try requireJobIdArg(obj);
        var record = try self.jobs.cancel(allocator, job_id);
        defer record.deinit(allocator);
        return jobHandleJson(allocator, &record);
    }

    fn toolValidate(self: *McpServer, allocator: std.mem.Allocator, arguments: *const JsonValue) !JsonValue {
        const obj = try validateArgsObject(arguments, &.{ "path", "idempotency_key" });
        const path = try requireArgString(obj, "path", 1, 4096);
        const key = try requireIdempotencyKey(obj);
        const resolved = try self.policy.resolveArtifact(allocator, path);
        defer allocator.free(resolved);
        var request = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = request };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPutString(allocator, &request, "path", resolved);
        var request_val = JsonValue{ .object = request };
        return self.submitJob(allocator, "validate", &request_val, key);
    }

    fn toolPortable(self: *McpServer, allocator: std.mem.Allocator, arguments: *const JsonValue) !JsonValue {
        const obj = try validateArgsObject(arguments, &.{ "src", "out", "idempotency_key", "assets_from" });
        const src = try requireArgString(obj, "src", 1, 4096);
        const out = try requireArgString(obj, "out", 1, 4096);
        const key = try requireIdempotencyKey(obj);
        var assets_from: ?[]const u8 = null;
        if (obj.getPtr("assets_from")) |v| {
            if (v.* != .null) {
                assets_from = asStringRange(v, 1, 4096) orelse return error.InvalidToolArguments;
            }
        }
        const resolved_src = try self.policy.resolveArtifact(allocator, src);
        defer allocator.free(resolved_src);
        const resolved_out = try self.policy.resolveOutput(allocator, out);
        defer allocator.free(resolved_out);
        var request = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = request };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPutString(allocator, &request, "src", resolved_src);
        try pipeline.jsonObjectPutString(allocator, &request, "out", resolved_out);
        if (assets_from) |assets| {
            const resolved_assets = try self.policy.resolveModel(allocator, assets);
            defer allocator.free(resolved_assets);
            try pipeline.jsonObjectPutString(allocator, &request, "assets_from", resolved_assets);
        }
        var request_val = JsonValue{ .object = request };
        return self.submitJob(allocator, "portable", &request_val, key);
    }

    pub fn readResource(
        self: *McpServer,
        allocator: std.mem.Allocator,
        uri: []const u8,
    ) ![]u8 {
        const route = try parseResourceUri(uri);
        return switch (route) {
            .job => |job| switch (job.kind) {
                .status => self.jobStatusResource(allocator, job.job_id),
                .events => self.jobEventsResource(allocator, job.job_id, job.cursor, job.limit),
                .log => self.jobLogResource(allocator, job.job_id, job.cursor, job.limit),
            },
            .artifact => |artifact| self.artifactEvidenceResource(
                allocator,
                artifact.artifact_id,
                artifact.kind,
                artifact.cursor,
                artifact.limit,
            ),
        };
    }

    pub fn readResourceOutcome(self: *McpServer, allocator: std.mem.Allocator, uri: []const u8) !ResourceOutcome {
        const bytes = self.readResource(allocator, uri) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return .{ .denied = resourceFailure(err) },
        };
        return .{ .ok = bytes };
    }

    fn jobStatusResource(self: *McpServer, allocator: std.mem.Allocator, job_id: []const u8) ![]u8 {
        var record = try self.jobs.status(allocator, job_id, 0, 1);
        defer record.deinit(allocator);
        var handle_json = try jobHandleJson(allocator, &record);
        defer handle_json.deinit(allocator);
        return jsonResource(allocator, &handle_json);
    }

    fn jobEventsResource(
        self: *McpServer,
        allocator: std.mem.Allocator,
        job_id: []const u8,
        cursor: i64,
        limit: i64,
    ) ![]u8 {
        try pageBounds(cursor, limit, MAX_EVENTS_PER_PAGE);
        var record = try self.jobs.status(allocator, job_id, cursor, limit);
        defer record.deinit(allocator);
        const events = record.get("events") orelse return error.InvalidJobRecord;
        if (events.* != .array) return error.InvalidJobRecord;

        var page = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = page };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPut(allocator, &page, "schema_version", .{ .integer = 1 });
        try pipeline.jsonObjectPutString(allocator, &page, "job_id", job_id);
        try pipeline.jsonObjectPut(allocator, &page, "cursor", .{ .integer = cursor });
        try pipeline.jsonObjectPut(allocator, &page, "events", .{ .array = try allocator.alloc(JsonValue, 0) });
        try pipeline.jsonObjectPut(allocator, &page, "next_cursor", .{ .integer = cursor });
        if (record.get("oldest_cursor")) |v| {
            try pipeline.jsonObjectPut(allocator, &page, "oldest_cursor", try pipeline.cloneJson(allocator, v));
        } else try pipeline.jsonObjectPut(allocator, &page, "oldest_cursor", .null);
        if (record.get("last_cursor")) |v| {
            try pipeline.jsonObjectPut(allocator, &page, "last_cursor", try pipeline.cloneJson(allocator, v));
        } else try pipeline.jsonObjectPut(allocator, &page, "last_cursor", .null);
        const truncated = record.getBool("events_truncated") orelse false;
        try pipeline.jsonObjectPut(allocator, &page, "events_truncated", .{ .boolean = truncated });

        const event_arr = events.array;
        for (event_arr) |event| {
            var page_val = JsonValue{ .object = page };
            var candidate_opt: ?JsonValue = try pipeline.cloneJson(allocator, &page_val);
            defer if (candidate_opt) |*c| c.deinit(allocator);
            var candidate = &candidate_opt.?;
            const ev_cursor = event.getInteger("cursor") orelse continue;
            {
                const ev_arr_ptr = candidate.object.getPtr("events") orelse continue;
                const old = ev_arr_ptr.array;
                const new_arr = blk: {
                    const cloned = try pipeline.cloneJson(allocator, &event);
                    errdefer {
                        var cv = cloned;
                        cv.deinit(allocator);
                    }
                    const arr = try allocator.alloc(JsonValue, old.len + 1);
                    @memcpy(arr[0..old.len], old);
                    arr[old.len] = cloned;
                    break :blk arr;
                };
                allocator.free(old);
                ev_arr_ptr.* = .{ .array = new_arr };
            }
            try pipeline.jsonObjectPut(allocator, &candidate.object, "next_cursor", .{ .integer = ev_cursor });
            const serialized = try pipeline.jsonToCompactAlloc(allocator, candidate);
            defer allocator.free(serialized);
            if (serialized.len > MAX_RESOURCE_BYTES) {
                const page_events = page.getPtr("events").?;
                if (page_events.array.len == 0) {
                    var omitted = JsonObject.empty;
                    defer {
                        var tmp = JsonValue{ .object = omitted };
                        tmp.deinit(allocator);
                    }
                    try pipeline.jsonObjectPut(allocator, &omitted, "cursor", .{ .integer = ev_cursor });
                    try pipeline.jsonObjectPut(allocator, &omitted, "omitted", .{ .boolean = true });
                    try pipeline.jsonObjectPutString(allocator, &omitted, "reason", "Event exceeds resource cap; read the log resource.");
                    const one = try allocator.alloc(JsonValue, 1);
                    one[0] = .{ .object = omitted };
                    omitted = JsonObject.empty;
                    allocator.free(page_events.array);
                    page_events.* = .{ .array = one };
                    try pipeline.jsonObjectPut(allocator, &page, "next_cursor", .{ .integer = ev_cursor });
                }
                break;
            }
            var old_page = JsonValue{ .object = page };
            old_page.deinit(allocator);
            page = candidate_opt.?.object;
            candidate_opt = null;
        }
        var page_val = JsonValue{ .object = page };
        return jsonResource(allocator, &page_val);
    }

    fn jobLogResource(
        self: *McpServer,
        allocator: std.mem.Allocator,
        job_id: []const u8,
        cursor: i64,
        limit: i64,
    ) ![]u8 {
        var record = try self.jobs.status(allocator, job_id, 0, 1);
        defer record.deinit(allocator);
        const state = record.getString("state") orelse "";
        try pageBounds(cursor, limit, MAX_PAGE_BYTES);
        const job_dir = try pipeline.pathJoin(allocator, self.jobs.root, job_id);
        defer allocator.free(job_dir);
        var page = filePage(allocator, self.io, job_dir, "worker.log", cursor, limit) catch |err| switch (err) {
            error.FileNotFound => blk: {
                const available_state = std.mem.eql(u8, state, "queued") or
                    std.mem.eql(u8, state, "cancelling") or
                    std.mem.eql(u8, state, "cancelled");
                if (!available_state) return err;
                var fallback = JsonObject.empty;
                errdefer {
                    var tmp = JsonValue{ .object = fallback };
                    tmp.deinit(allocator);
                }
                try pipeline.jsonObjectPut(allocator, &fallback, "schema_version", .{ .integer = 1 });
                try pipeline.jsonObjectPutString(allocator, &fallback, "encoding", "base64");
                try pipeline.jsonObjectPutString(allocator, &fallback, "data", "");
                try pipeline.jsonObjectPut(allocator, &fallback, "cursor", .{ .integer = cursor });
                try pipeline.jsonObjectPut(allocator, &fallback, "next_cursor", .{ .integer = cursor });
                try pipeline.jsonObjectPut(allocator, &fallback, "size_bytes", .{ .integer = 0 });
                try pipeline.jsonObjectPut(allocator, &fallback, "eof", .{ .boolean = true });
                try pipeline.jsonObjectPut(allocator, &fallback, "available", .{ .boolean = false });
                break :blk JsonValue{ .object = fallback };
            },
            else => return err,
        };
        defer page.deinit(allocator);
        var result = JsonObject.empty;
        defer {
            var tmp = JsonValue{ .object = result };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPutString(allocator, &result, "job_id", job_id);
        if (page == .object) {
            var it = page.object.iterator();
            while (it.next()) |entry| {
                try pipeline.jsonObjectPut(allocator, &result, entry.key_ptr.*, try pipeline.cloneJson(allocator, entry.value_ptr));
            }
        }
        var result_val = JsonValue{ .object = result };
        return jsonResource(allocator, &result_val);
    }

    fn artifactEvidenceResource(
        self: *McpServer,
        allocator: std.mem.Allocator,
        artifact_id: []const u8,
        kind: []const u8,
        cursor: i64,
        limit: i64,
    ) ![]u8 {
        if (!isArtifactId(artifact_id)) return error.InvalidResource;
        if (!artifactKindName(kind) and !std.mem.eql(u8, kind, "support")) return error.InvalidResource;
        try pageBounds(cursor, limit, MAX_PAGE_BYTES);
        const path = try self.policy.resolveArtifact(allocator, artifact_id);
        defer allocator.free(path);
        if (!(try pipeline.pathIsDir(self.io, allocator, path))) return error.InvalidResource;
        if (std.mem.eql(u8, kind, "support")) {
            if (cursor != 0) return error.InvalidResource;
            var evidence = std.ArrayList([]const u8).empty;
            defer evidence.deinit(allocator);
            const kinds = [_][]const u8{ "manifest", "report", "quality" };
            for (kinds) |k| {
                const files = artifactFilesFor(k) orelse continue;
                var present = false;
                for (files) |file_name| {
                    const full = try pipeline.pathJoin(allocator, path, file_name);
                    defer allocator.free(full);
                    if (try pipeline.pathIsFile(self.io, allocator, full)) {
                        present = true;
                        break;
                    }
                }
                if (present) try evidence.append(allocator, k);
            }
            var obj = JsonObject.empty;
            defer {
                var tmp = JsonValue{ .object = obj };
                tmp.deinit(allocator);
            }
            try pipeline.jsonObjectPut(allocator, &obj, "schema_version", .{ .integer = 1 });
            try pipeline.jsonObjectPutString(allocator, &obj, "artifact_id", artifact_id);
            {
                const arr = try allocator.alloc(JsonValue, evidence.items.len);
                var filled: usize = 0;
                errdefer {
                    for (arr[0..filled]) |*item| item.deinit(allocator);
                    allocator.free(arr);
                }
                for (evidence.items) |name| {
                    arr[filled] = try pipeline.jsonString(allocator, name);
                    filled += 1;
                }
                try pipeline.jsonObjectPut(allocator, &obj, "evidence", .{ .array = arr });
            }
            try pipeline.jsonObjectPutString(allocator, &obj, "validation", "Use hi2_validate; metadata presence is not validation.");
            try pipeline.jsonObjectPutString(allocator, &obj, "quality_context", "dense_numerical");
            try pipeline.jsonObjectPutString(allocator, &obj, "native_runtime", "not_measured");
            try pipeline.jsonObjectPutString(allocator, &obj, "sdk", SDK_VERSION);
            try pipeline.jsonObjectPut(allocator, &obj, "resource_page_bytes", .{ .integer = MAX_PAGE_BYTES });
            var val = JsonValue{ .object = obj };
            return jsonResource(allocator, &val);
        }
        const files = artifactFilesFor(kind) orelse return error.InvalidResource;
        for (files) |file_name| {
            const full = try pipeline.pathJoin(allocator, path, file_name);
            defer allocator.free(full);
            if (!(try pipeline.pathIsFile(self.io, allocator, full))) continue;
            const checked = try self.policy.resolveArtifact(allocator, full);
            defer allocator.free(checked);
            const parent = std.fs.path.dirname(checked) orelse return error.InvalidResource;
            if (!std.mem.eql(u8, parent, path)) return error.InvalidResource;
            var page = try filePage(allocator, self.io, path, file_name, cursor, limit);
            defer page.deinit(allocator);
            var obj = JsonObject.empty;
            defer {
                var tmp = JsonValue{ .object = obj };
                tmp.deinit(allocator);
            }
            try pipeline.jsonObjectPutString(allocator, &obj, "artifact_id", artifact_id);
            try pipeline.jsonObjectPutString(allocator, &obj, "kind", kind);
            if (page == .object) {
                var it = page.object.iterator();
                while (it.next()) |entry| {
                    try pipeline.jsonObjectPut(allocator, &obj, entry.key_ptr.*, try pipeline.cloneJson(allocator, entry.value_ptr));
                }
            }
            var val = JsonValue{ .object = obj };
            return jsonResource(allocator, &val);
        }
        return error.InvalidResource;
    }
};

// ---------------------------------------------------------------------------
// Stdio JSON-RPC 2.0 transport helpers
// ---------------------------------------------------------------------------

pub const JSONRPC_VERSION: []const u8 = "2.0";
pub const PARSE_ERROR: i32 = -32700;
pub const INVALID_REQUEST: i32 = -32600;

fn invalidParamsReply(message: []const u8) JsonRpcSession.Reply {
    return .{ .err = .{ .code = INVALID_PARAMS, .message = message } };
}

fn encodeRpcResult(
    allocator: std.mem.Allocator,
    id: ?*const JsonValue,
    result: JsonValue,
) ![]u8 {
    var result_val = result;
    defer result_val.deinit(allocator);
    var response = JsonValue{ .object = JsonObject.empty };
    defer response.deinit(allocator);
    try pipeline.jsonObjectPutString(allocator, &response.object, "jsonrpc", JSONRPC_VERSION);
    if (id) |v| {
        try pipeline.jsonObjectPut(allocator, &response.object, "id", try pipeline.cloneJson(allocator, v));
    } else {
        try pipeline.jsonObjectPut(allocator, &response.object, "id", .null);
    }
    try pipeline.jsonObjectPut(allocator, &response.object, "result", result_val);
    result_val = .null;
    return try pipeline.jsonToCompactAlloc(allocator, &response);
}

fn encodeRpcError(
    allocator: std.mem.Allocator,
    id: ?*const JsonValue,
    code: i32,
    message: []const u8,
) ![]u8 {
    var response = JsonValue{ .object = JsonObject.empty };
    defer response.deinit(allocator);
    try pipeline.jsonObjectPutString(allocator, &response.object, "jsonrpc", JSONRPC_VERSION);
    if (id) |v| {
        try pipeline.jsonObjectPut(allocator, &response.object, "id", try pipeline.cloneJson(allocator, v));
    } else {
        try pipeline.jsonObjectPut(allocator, &response.object, "id", .null);
    }
    var error_obj = JsonValue{ .object = JsonObject.empty };
    defer error_obj.deinit(allocator);
    try pipeline.jsonObjectPut(allocator, &error_obj.object, "code", .{ .integer = code });
    try pipeline.jsonObjectPutString(allocator, &error_obj.object, "message", message);
    try pipeline.jsonObjectPut(allocator, &response.object, "error", error_obj);
    error_obj = .null;
    return try pipeline.jsonToCompactAlloc(allocator, &response);
}

fn toolInputSchema(allocator: std.mem.Allocator, tool: Tool) !JsonValue {
    var properties = JsonValue{ .object = JsonObject.empty };
    errdefer properties.deinit(allocator);
    var required = std.ArrayList(JsonValue).empty;
    defer {
        for (required.items) |*item| item.deinit(allocator);
        required.deinit(allocator);
    }
    for (tool.arguments()) |arg| {
        var property = JsonValue{ .object = JsonObject.empty };
        errdefer property.deinit(allocator);
        const is_object_arg = (tool == .hi2_plan and std.mem.eql(u8, arg.name, "recipe")) or
            (tool == .hi2_evaluate and std.mem.eql(u8, arg.name, "request"));
        try pipeline.jsonObjectPutString(
            allocator,
            &property.object,
            "type",
            if (is_object_arg) "object" else "string",
        );
        if (tool == .hi2_inspect and std.mem.eql(u8, arg.name, "kind")) {
            const enum_vals = try allocator.alloc(JsonValue, 2);
            var enum_filled: usize = 0;
            var enum_owned = true;
            errdefer if (enum_owned) {
                for (enum_vals[0..enum_filled]) |*v| v.deinit(allocator);
                allocator.free(enum_vals);
            };
            for ([_][]const u8{ "model", "artifact" }) |enum_name| {
                enum_vals[enum_filled] = try pipeline.jsonString(allocator, enum_name);
                enum_filled += 1;
            }
            try pipeline.jsonObjectPut(allocator, &property.object, "enum", .{ .array = enum_vals });
            enum_owned = false;
        }
        try pipeline.jsonObjectPut(allocator, &properties.object, arg.name, property);
        property = .null;
        if (arg.required) {
            var name_val = try pipeline.jsonString(allocator, arg.name);
            errdefer name_val.deinit(allocator);
            try required.append(allocator, name_val);
            name_val = .null;
        }
    }
    var schema = JsonValue{ .object = JsonObject.empty };
    errdefer schema.deinit(allocator);
    try pipeline.jsonObjectPutString(allocator, &schema.object, "type", "object");
    try pipeline.jsonObjectPut(allocator, &schema.object, "properties", properties);
    properties = .null;
    const req_slice = try required.toOwnedSlice(allocator);
    try pipeline.jsonObjectPut(allocator, &schema.object, "required", .{ .array = req_slice });
    try pipeline.jsonObjectPut(allocator, &schema.object, "additionalProperties", .{ .boolean = false });
    return schema;
}

fn toolSuccessResult(allocator: std.mem.Allocator, structured: *const JsonValue) !JsonValue {
    const text = try pipeline.jsonToCompactAlloc(allocator, structured);
    defer allocator.free(text);
    var item = JsonValue{ .object = JsonObject.empty };
    errdefer item.deinit(allocator);
    try pipeline.jsonObjectPutString(allocator, &item.object, "type", "text");
    try pipeline.jsonObjectPutString(allocator, &item.object, "text", text);
    const content = try allocator.alloc(JsonValue, 1);
    content[0] = item;
    item = .null;
    var result = JsonValue{ .object = JsonObject.empty };
    errdefer result.deinit(allocator);
    try pipeline.jsonObjectPut(allocator, &result.object, "content", .{ .array = content });
    try pipeline.jsonObjectPut(allocator, &result.object, "structuredContent", try pipeline.cloneJson(allocator, structured));
    try pipeline.jsonObjectPut(allocator, &result.object, "isError", .{ .boolean = false });
    return result;
}

fn toolErrorResult(allocator: std.mem.Allocator, err: ToolError) !JsonValue {
    var item = JsonValue{ .object = JsonObject.empty };
    errdefer item.deinit(allocator);
    try pipeline.jsonObjectPutString(allocator, &item.object, "type", "text");
    try pipeline.jsonObjectPutString(allocator, &item.object, "text", err.message);
    const content = try allocator.alloc(JsonValue, 1);
    content[0] = item;
    item = .null;
    var structured = JsonValue{ .object = JsonObject.empty };
    errdefer structured.deinit(allocator);
    try pipeline.jsonObjectPutString(allocator, &structured.object, "code", err.code);
    try pipeline.jsonObjectPutString(allocator, &structured.object, "message", err.message);
    var result = JsonValue{ .object = JsonObject.empty };
    errdefer result.deinit(allocator);
    try pipeline.jsonObjectPut(allocator, &result.object, "content", .{ .array = content });
    try pipeline.jsonObjectPut(allocator, &result.object, "structuredContent", structured);
    structured = .null;
    try pipeline.jsonObjectPut(allocator, &result.object, "isError", .{ .boolean = true });
    return result;
}

pub const JsonRpcSession = struct {
    pub const Reply = union(enum) {
        result: JsonValue,
        err: JsonRpcError,
        no_reply,
    };

    server: *McpServer,
    initialized: bool = false,
    shutdown_requested: bool = false,

    pub fn init(server: *McpServer) JsonRpcSession {
        return .{ .server = server };
    }

    pub fn handleLine(self: *JsonRpcSession, allocator: std.mem.Allocator, line: []const u8) !?[]u8 {
        const trimmed = std.mem.trim(u8, line, " \t\r\n");
        if (trimmed.len == 0) return null;
        var request = pipeline.parseJson(allocator, trimmed) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return try encodeRpcError(allocator, null, PARSE_ERROR, "Parse error"),
        };
        defer request.deinit(allocator);
        return try self.handleRequest(allocator, &request);
    }

    pub fn handleRequest(
        self: *JsonRpcSession,
        allocator: std.mem.Allocator,
        request: *const JsonValue,
    ) !?[]u8 {
        if (request.* != .object) {
            return try encodeRpcError(allocator, null, INVALID_REQUEST, "Invalid Request");
        }
        const id_val: ?*const JsonValue = request.get("id");
        const version_val = request.get("jsonrpc") orelse
            return try encodeRpcError(allocator, id_val, INVALID_REQUEST, "Invalid Request: jsonrpc must be \"2.0\"");
        const version = version_val.asString() orelse
            return try encodeRpcError(allocator, id_val, INVALID_REQUEST, "Invalid Request: jsonrpc must be \"2.0\"");
        if (!std.mem.eql(u8, version, JSONRPC_VERSION)) {
            return try encodeRpcError(allocator, id_val, INVALID_REQUEST, "Invalid Request: jsonrpc must be \"2.0\"");
        }
        const method_val = request.get("method") orelse
            return try encodeRpcError(allocator, id_val, INVALID_REQUEST, "Invalid Request: method is required");
        const method = method_val.asString() orelse
            return try encodeRpcError(allocator, id_val, INVALID_REQUEST, "Invalid Request: method must be a string");
        if (method.len == 0) {
            return try encodeRpcError(allocator, id_val, INVALID_REQUEST, "Invalid Request: method must be a string");
        }
        const params: ?*const JsonValue = request.get("params");
        const reply: Reply = blk: {
            if (std.mem.eql(u8, method, "initialize")) {
                self.initialized = true;
                break :blk .{ .result = try self.initializeResult(allocator) };
            }
            if (std.mem.eql(u8, method, "notifications/initialized") or
                std.mem.eql(u8, method, "initialized"))
            {
                break :blk .no_reply;
            }
            if (std.mem.eql(u8, method, "ping")) {
                break :blk .{ .result = .{ .object = JsonObject.empty } };
            }
            if (std.mem.eql(u8, method, "tools/list")) {
                break :blk .{ .result = try self.toolsListResult(allocator) };
            }
            if (std.mem.eql(u8, method, "tools/call")) {
                break :blk try self.toolsCallReply(allocator, params);
            }
            if (std.mem.eql(u8, method, "resources/list")) {
                break :blk .{ .result = try self.resourcesListResult(allocator) };
            }
            if (std.mem.eql(u8, method, "resources/read")) {
                break :blk try self.resourcesReadReply(allocator, params);
            }
            if (std.mem.eql(u8, method, "shutdown")) {
                self.shutdown_requested = true;
                break :blk .{ .result = .{ .object = JsonObject.empty } };
            }
            if (std.mem.eql(u8, method, "exit")) {
                self.shutdown_requested = true;
                break :blk .no_reply;
            }
            break :blk .{ .err = .{ .code = METHOD_NOT_FOUND, .message = "Method not found" } };
        };
        return try self.finishReply(allocator, id_val, reply);
    }

    fn finishReply(
        self: *JsonRpcSession,
        allocator: std.mem.Allocator,
        id_val: ?*const JsonValue,
        reply: Reply,
    ) !?[]u8 {
        _ = self;
        switch (reply) {
            .no_reply => return null,
            .err => |e| {
                if (id_val == null) return null;
                return try encodeRpcError(allocator, id_val, e.code, e.message);
            },
            .result => |result| {
                if (id_val == null) {
                    var owned = result;
                    owned.deinit(allocator);
                    return null;
                }
                return try encodeRpcResult(allocator, id_val, result);
            },
        }
    }

    fn initializeResult(self: *const JsonRpcSession, allocator: std.mem.Allocator) !JsonValue {
        _ = self;
        var result = JsonValue{ .object = JsonObject.empty };
        errdefer result.deinit(allocator);
        try pipeline.jsonObjectPutString(allocator, &result.object, "protocolVersion", PROTOCOL_VERSION);
        var capabilities = JsonValue{ .object = JsonObject.empty };
        errdefer capabilities.deinit(allocator);
        {
            var tools_cap = JsonValue{ .object = JsonObject.empty };
            errdefer tools_cap.deinit(allocator);
            try pipeline.jsonObjectPut(allocator, &tools_cap.object, "listChanged", .{ .boolean = false });
            try pipeline.jsonObjectPut(allocator, &capabilities.object, "tools", tools_cap);
            tools_cap = .null;
        }
        {
            var resources_cap = JsonValue{ .object = JsonObject.empty };
            errdefer resources_cap.deinit(allocator);
            try pipeline.jsonObjectPut(allocator, &resources_cap.object, "subscribe", .{ .boolean = false });
            try pipeline.jsonObjectPut(allocator, &resources_cap.object, "listChanged", .{ .boolean = false });
            try pipeline.jsonObjectPut(allocator, &capabilities.object, "resources", resources_cap);
            resources_cap = .null;
        }
        try pipeline.jsonObjectPut(allocator, &result.object, "capabilities", capabilities);
        capabilities = .null;
        var server_info = JsonValue{ .object = JsonObject.empty };
        errdefer server_info.deinit(allocator);
        try pipeline.jsonObjectPutString(allocator, &server_info.object, "name", SERVER_NAME);
        try pipeline.jsonObjectPutString(allocator, &server_info.object, "version", SERVER_VERSION);
        try pipeline.jsonObjectPut(allocator, &result.object, "serverInfo", server_info);
        server_info = .null;
        try pipeline.jsonObjectPutString(allocator, &result.object, "instructions", SERVER_INSTRUCTIONS);
        return result;
    }

    fn toolsListResult(self: *const JsonRpcSession, allocator: std.mem.Allocator) !JsonValue {
        var list = std.ArrayList(JsonValue).empty;
        defer {
            for (list.items) |*item| item.deinit(allocator);
            list.deinit(allocator);
        }
        for (self.server.tools()) |tool| {
            var tool_obj = JsonValue{ .object = JsonObject.empty };
            errdefer tool_obj.deinit(allocator);
            try pipeline.jsonObjectPutString(allocator, &tool_obj.object, "name", tool.name());
            try pipeline.jsonObjectPutString(allocator, &tool_obj.object, "description", tool.description());
            try pipeline.jsonObjectPut(allocator, &tool_obj.object, "inputSchema", try toolInputSchema(allocator, tool));
            try list.append(allocator, tool_obj);
            tool_obj = .null;
        }
        const tools_arr = try list.toOwnedSlice(allocator);
        var result = JsonValue{ .object = JsonObject.empty };
        errdefer result.deinit(allocator);
        try pipeline.jsonObjectPut(allocator, &result.object, "tools", .{ .array = tools_arr });
        return result;
    }

    fn toolsCallReply(
        self: *JsonRpcSession,
        allocator: std.mem.Allocator,
        params: ?*const JsonValue,
    ) !Reply {
        const params_val = params orelse return invalidParamsReply("tools/call requires params with a tool name");
        if (params_val.* != .object) return invalidParamsReply("tools/call params must be an object");
        const name_val = params_val.get("name") orelse return invalidParamsReply("tools/call requires params.name");
        const name = name_val.asString() orelse return invalidParamsReply("tools/call params.name must be a string");
        var empty_args = JsonValue{ .object = JsonObject.empty };
        const arguments: *const JsonValue = if (params_val.get("arguments")) |a| a else &empty_args;
        if (arguments.* != .object) return invalidParamsReply("tools/call params.arguments must be an object");
        var outcome = self.server.callTool(allocator, name, arguments);
        switch (outcome) {
            .ok => |*value| {
                defer value.deinit(allocator);
                return .{ .result = try toolSuccessResult(allocator, value) };
            },
            .err => |e| {
                if (std.mem.eql(u8, e.code, "unknown_tool")) return invalidParamsReply(e.message);
                return .{ .result = try toolErrorResult(allocator, e) };
            },
        }
    }

    fn resourcesListResult(self: *const JsonRpcSession, allocator: std.mem.Allocator) !JsonValue {
        var resources = std.ArrayList(JsonValue).empty;
        defer {
            for (resources.items) |*item| item.deinit(allocator);
            resources.deinit(allocator);
        }
        const names = try pipeline.listDirAlloc(allocator, self.server.jobs.io, self.server.jobs.root);
        defer pipeline.freeNameList(allocator, names);
        std.mem.sort([]u8, names, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);
        const kinds = [_]struct { kind: []const u8, description: []const u8 }{
            .{ .kind = "status", .description = "Compact durable job status" },
            .{ .kind = "events", .description = "Bounded durable job events page" },
            .{ .kind = "log", .description = "Bounded durable job log page" },
        };
        for (names) |name| {
            pipeline.validateJobId(name) catch continue;
            for (kinds) |entry| {
                const uri = try std.fmt.allocPrint(allocator, "hi2://jobs/{s}/{s}", .{ name, entry.kind });
                defer allocator.free(uri);
                const display = try std.fmt.allocPrint(allocator, "Job {s} {s}", .{ name, entry.kind });
                defer allocator.free(display);
                var item = JsonValue{ .object = JsonObject.empty };
                errdefer item.deinit(allocator);
                try pipeline.jsonObjectPutString(allocator, &item.object, "uri", uri);
                try pipeline.jsonObjectPutString(allocator, &item.object, "name", display);
                try pipeline.jsonObjectPutString(allocator, &item.object, "description", entry.description);
                try pipeline.jsonObjectPutString(allocator, &item.object, "mimeType", "application/json");
                try resources.append(allocator, item);
                item = .null;
            }
        }
        const arr = try resources.toOwnedSlice(allocator);
        var result = JsonValue{ .object = JsonObject.empty };
        errdefer result.deinit(allocator);
        try pipeline.jsonObjectPut(allocator, &result.object, "resources", .{ .array = arr });
        return result;
    }

    fn resourcesReadReply(
        self: *JsonRpcSession,
        allocator: std.mem.Allocator,
        params: ?*const JsonValue,
    ) !Reply {
        const params_val = params orelse return invalidParamsReply("resources/read requires params.uri");
        if (params_val.* != .object) return invalidParamsReply("resources/read params must be an object");
        const uri_val = params_val.get("uri") orelse return invalidParamsReply("resources/read requires params.uri");
        const uri = uri_val.asString() orelse return invalidParamsReply("resources/read params.uri must be a string");
        if (uri.len == 0) return invalidParamsReply("resources/read params.uri must be nonempty");
        const outcome = self.server.readResourceOutcome(allocator, uri) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                const failure = resourceFailure(err);
                return .{ .err = .{ .code = failure.code, .message = failure.message } };
            },
        };
        switch (outcome) {
            .ok => |bytes| {
                defer allocator.free(bytes);
                var item = JsonValue{ .object = JsonObject.empty };
                errdefer item.deinit(allocator);
                try pipeline.jsonObjectPutString(allocator, &item.object, "uri", uri);
                try pipeline.jsonObjectPutString(allocator, &item.object, "mimeType", "application/json");
                try pipeline.jsonObjectPutString(allocator, &item.object, "text", bytes);
                const contents = try allocator.alloc(JsonValue, 1);
                contents[0] = item;
                item = .null;
                var result = JsonValue{ .object = JsonObject.empty };
                errdefer result.deinit(allocator);
                try pipeline.jsonObjectPut(allocator, &result.object, "contents", .{ .array = contents });
                return .{ .result = result };
            },
            .denied => |e| return .{ .err = .{ .code = e.code, .message = e.message } },
        }
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "service public API surface compiles" {
    std.testing.refAllDecls(@This());
}

fn testWriteFile(io: std.Io, path: []const u8, bytes: []const u8) !void {
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    try pipeline.atomicWriteFile(io, path, bytes);
}

fn testMakeTinyModel(allocator: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    try std.Io.Dir.cwd().createDirPath(io, dir);
    const cfg_path = try pipeline.pathJoin(allocator, dir, "config.json");
    defer allocator.free(cfg_path);
    try testWriteFile(io, cfg_path, "{\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3ForCausalLM\"],\"num_hidden_layers\":2,\"hidden_size\":128}");
    const header = "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"F16\",\"shape\":[16,128],\"data_offsets\":[0,4096]}}";
    const data_len: usize = 16 * 128 * 2;
    const bytes = try allocator.alloc(u8, 8 + header.len + data_len);
    defer allocator.free(bytes);
    std.mem.writeInt(u64, bytes[0..8], @intCast(header.len), .little);
    @memcpy(bytes[8 .. 8 + header.len], header);
    @memset(bytes[8 + header.len ..], 0);
    const st_path = try pipeline.pathJoin(allocator, dir, "model.safetensors");
    defer allocator.free(st_path);
    try testWriteFile(io, st_path, bytes);
}

fn testMakeToyQuantModel(allocator: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    try std.Io.Dir.cwd().createDirPath(io, dir);
    const cfg_path = try pipeline.pathJoin(allocator, dir, "config.json");
    defer allocator.free(cfg_path);
    try testWriteFile(io, cfg_path, "{\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3ForCausalLM\"],\"num_hidden_layers\":1,\"hidden_size\":128}");
    const header = "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"F16\",\"shape\":[16,128],\"data_offsets\":[0,4096]},\"model.layers.0.input_layernorm.weight\":{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[4096,4352]}}";
    const matrix_len: usize = 16 * 128 * 2;
    const norm_len: usize = 128 * 2;
    const bytes = try allocator.alloc(u8, 8 + header.len + matrix_len + norm_len);
    defer allocator.free(bytes);
    std.mem.writeInt(u64, bytes[0..8], @intCast(header.len), .little);
    @memcpy(bytes[8 .. 8 + header.len], header);
    const data_base = 8 + header.len;
    for (0..16 * 128) |i| {
        const centered: f32 = @as(f32, @floatFromInt(i % 37)) - 18.0;
        const value: f16 = @floatCast(centered / 18.0);
        std.mem.writeInt(u16, bytes[data_base + i * 2 ..][0..2], @bitCast(value), .little);
    }
    for (0..128) |i| {
        const value: f16 = @floatCast(0.25 + @as(f32, @floatFromInt(i % 5)) * 0.1);
        std.mem.writeInt(u16, bytes[data_base + matrix_len + i * 2 ..][0..2], @bitCast(value), .little);
    }
    const st_path = try pipeline.pathJoin(allocator, dir, "model.safetensors");
    defer allocator.free(st_path);
    try testWriteFile(io, st_path, bytes);
}

fn testReportWaitTimeout(
    allocator: std.mem.Allocator,
    io: std.Io,
    record: *const JsonValue,
    job_id: []const u8,
) void {
    const state = record.getString("state") orelse "unknown";
    std.debug.print("testWaitJobTerminal timeout: job_id={s} state={s}\n", .{ job_id, state });
    if (pipeline.jsonToCompactAlloc(allocator, record)) |compact| {
        defer allocator.free(compact);
        std.debug.print("status={s}\n", .{compact});
    } else |_| {}
    if (record.getString("log_path")) |log_path| {
        if (pipeline.readFileAlloc(io, allocator, log_path, 64 * 1024)) |bytes| {
            defer allocator.free(bytes);
            std.debug.print("worker.log({s})={s}\n", .{ log_path, bytes });
        } else |err| {
            std.debug.print("worker.log({s}) error={s}\n", .{ log_path, @errorName(err) });
        }
        if (std.fs.path.dirname(log_path)) |dir| {
            const supervisor_log = pipeline.pathJoin(allocator, dir, "supervisor.log") catch null;
            if (supervisor_log) |path| {
                defer allocator.free(path);
                if (pipeline.readFileAlloc(io, allocator, path, 64 * 1024)) |bytes| {
                    defer allocator.free(bytes);
                    std.debug.print("supervisor.log({s})={s}\n", .{ path, bytes });
                } else |err| {
                    std.debug.print("supervisor.log({s}) error={s}\n", .{ path, @errorName(err) });
                }
            }
        }
    }
}

fn testWaitJobTerminal(
    allocator: std.mem.Allocator,
    io: std.Io,
    store: *JobStore,
    job_id: []const u8,
) !JsonValue {
    const start_ns = std.Io.Clock.awake.now(io).nanoseconds;
    while (true) {
        var record = try store.status(allocator, job_id, 0, pipeline.MAX_STATUS_EVENTS);
        const state = record.getString("state") orelse "";
        if (std.mem.eql(u8, state, "succeeded") or
            std.mem.eql(u8, state, "failed") or
            std.mem.eql(u8, state, "interrupted") or
            std.mem.eql(u8, state, "cancelled"))
        {
            return record;
        }
        const now_ns = std.Io.Clock.awake.now(io).nanoseconds;
        if (now_ns - start_ns > 20_000_000_000) {
            testReportWaitTimeout(allocator, io, &record, job_id);
            record.deinit(allocator);
            return error.TestTimeout;
        }
        record.deinit(allocator);
        io.sleep(std.Io.Duration.fromMilliseconds(10), .awake) catch {};
    }
}

fn testParse(allocator: std.mem.Allocator, text: []const u8) !JsonValue {
    return pipeline.parseJson(allocator, text);
}

test "service recipe and evaluation request validation" {
    const alloc = std.testing.allocator;
    var valid = try testParse(alloc, "{\"schema_version\":1,\"config\":{\"src\":\"/models/tiny\",\"dst\":\"/out/run\",\"devices\":[\"cpu\"],\"allow_nonproduction\":true,\"bits\":[2,4,6]}}");
    defer valid.deinit(alloc);
    try validateRecipeInput(&valid);

    const bad_docs = [_][]const u8{
        "{\"schema_version\":true,\"config\":{\"src\":\"/m\",\"dst\":\"/o\"}}",
        "{\"schema_version\":2,\"config\":{\"src\":\"/m\",\"dst\":\"/o\"}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"/m\",\"dst\":\"/o\",\"unknown\":1}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"/m\",\"dst\":\"/o\",\"workdir\":\"/w\"}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"/m\",\"dst\":\"/o\",\"cache_dir\":\"/c\"}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"/m\",\"dst\":\"/o\",\"devices\":[]}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"/m\",\"dst\":\"/o\",\"devices\":[\"mps\"]}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"/m\",\"dst\":\"/o\",\"seq_len\":\"bad\"}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"/m\",\"dst\":\"/o\",\"seq_len\":0}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"/m\",\"dst\":\"/o\",\"bits\":[]}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"/m\",\"dst\":\"/o\",\"bits\":[2,5]}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"/m\",\"dst\":\"/o\",\"bits\":[2,3,4,6,8]}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"/m\",\"dst\":\"/o\",\"target_bpw\":0}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"/m\",\"dst\":\"/o\",\"format_version\":\"6.0\"}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"/m\",\"dst\":\"/o\",\"devices\":[\"cpu:0\"]}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"\",\"dst\":\"/o\"}}",
        "{\"schema_version\":1,\"config\":{\"src\":\"/m\"}}",
    };
    for (bad_docs) |doc_text| {
        var doc = try testParse(alloc, doc_text);
        defer doc.deinit(alloc);
        try std.testing.expectError(error.InvalidRecipeInput, validateRecipeInput(&doc));
    }

    var eval_doc = try testParse(alloc, "{\"src\":\"/m\",\"dst\":\"/a\",\"text\":\"/c/t.txt\"}");
    defer eval_doc.deinit(alloc);
    var ev = try parseEvaluation(alloc, &eval_doc);
    defer ev.deinit();
    try std.testing.expectEqualStrings("/m", ev.src);
    try std.testing.expectEqual(@as(i64, 8), ev.samples);
    try std.testing.expectEqual(@as(i64, 2048), ev.seq_len);
    try std.testing.expectEqualStrings("cpu", ev.device);
    try std.testing.expectEqualStrings("float32", ev.dtype);

    const bad_eval = [_][]const u8{
        "{\"src\":\"/m\",\"dst\":\"/a\",\"text\":\"/c/t.txt\",\"samples\":0}",
        "{\"src\":\"/m\",\"dst\":\"/a\",\"text\":\"/c/t.txt\",\"samples\":4097}",
        "{\"src\":\"/m\",\"dst\":\"/a\",\"text\":\"/c/t.txt\",\"seq_len\":1}",
        "{\"src\":\"/m\",\"dst\":\"/a\",\"text\":\"/c/t.txt\",\"max_kld\":-1}",
        "{\"src\":\"/m\",\"dst\":\"/a\",\"text\":\"/c/t.txt\",\"max_ppl_ratio\":0}",
        "{\"src\":\"/m\",\"dst\":\"/a\",\"text\":\"/c/t.txt\",\"device\":\"shell:command\"}",
        "{\"src\":\"/m\",\"dst\":\"/a\",\"text\":\"/c/t.txt\",\"device\":\"cuda:1,cpu\"}",
        "{\"src\":\"/m\",\"dst\":\"/a\",\"text\":\"/c/t.txt\",\"credential\":\"hidden\"}",
        "{\"src\":\"/m\",\"dst\":\"/a\",\"text\":\"/c/t.txt\",\"excluded\":[\"/x\"],\"unknown\":1}",
    };
    for (bad_eval) |doc_text| {
        var doc = try testParse(alloc, doc_text);
        defer doc.deinit(alloc);
        try std.testing.expectError(error.InvalidEvaluationRequest, parseEvaluation(alloc, &doc));
    }
}

test "mcp server resolves tools, plans, submits idempotent jobs, and cancels" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);

    const model_root = try pipeline.pathJoin(alloc, root, "models");
    defer alloc.free(model_root);
    const model_dir = try pipeline.pathJoin(alloc, model_root, "tiny");
    defer alloc.free(model_dir);
    const calib_root = try pipeline.pathJoin(alloc, root, "calib");
    defer alloc.free(calib_root);
    const out_root = try pipeline.pathJoin(alloc, root, "outputs");
    defer alloc.free(out_root);
    const state_root = try pipeline.pathJoin(alloc, root, "state");
    defer alloc.free(state_root);
    const artifact_dir = try pipeline.pathJoin(alloc, out_root, "artifact");
    defer alloc.free(artifact_dir);
    const other_artifact = try pipeline.pathJoin(alloc, out_root, "other-artifact");
    defer alloc.free(other_artifact);
    try testMakeTinyModel(alloc, io, model_dir);
    try std.Io.Dir.cwd().createDirPath(io, calib_root);
    try std.Io.Dir.cwd().createDirPath(io, artifact_dir);
    try std.Io.Dir.cwd().createDirPath(io, other_artifact);
    const artifact_marker = try pipeline.pathJoin(alloc, artifact_dir, "readme.txt");
    defer alloc.free(artifact_marker);
    try testWriteFile(io, artifact_marker, "artifact");

    var policy = try WorkspacePolicy.init(
        alloc,
        io,
        &.{model_root},
        &.{calib_root},
        &.{out_root},
        state_root,
    );
    defer policy.deinit();
    const jobs_root = try pipeline.pathJoin(alloc, state_root, "jobs");
    defer alloc.free(jobs_root);
    var store = try JobStore.init(alloc, io, jobs_root);
    defer store.deinit();
    var server = try McpServer.init(alloc, io, &policy, &store, .{});
    var enabled_server = try McpServer.init(alloc, io, &policy, &store, .{ .enable_tasks = true });

    // Tool resolution and naming.
    try std.testing.expectEqual(@as(usize, 0), server.enabledExtensions().len);
    try std.testing.expect(server.taskExtension() == null);
    try std.testing.expectEqual(@as(usize, 1), enabled_server.enabledExtensions().len);
    try std.testing.expectEqualStrings(EXTENSION_ID, enabled_server.enabledExtensions()[0]);
    try std.testing.expect(enabled_server.taskExtension() != null);
    try std.testing.expectEqual(@as(usize, 9), server.tools().len);
    try std.testing.expectEqual(Tool.hi2_quantize, resolveTool("hi2_quantize").?);
    try std.testing.expect(resolveTool("no_such_tool") == null);
    try std.testing.expect(Tool.hi2_status.readonly());
    try std.testing.expect(!Tool.hi2_cancel.readonly());
    try std.testing.expect(isTaskTool("hi2_quantize"));
    try std.testing.expect(!isTaskTool("hi2_status"));

    // Inspect metadata without creating output.
    const inspect_text = try std.fmt.allocPrint(alloc, "{{\"path\":\"{s}\"}}", .{model_dir});
    defer alloc.free(inspect_text);
    var inspect_args_val = try testParse(alloc, inspect_text);
    defer inspect_args_val.deinit(alloc);
    var inspect_outcome = server.callTool(alloc, "hi2_inspect", &inspect_args_val);
    switch (inspect_outcome) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expect(std.mem.startsWith(u8, val.getString("resource_id").?, "model:"));
            try std.testing.expect(val.get("summary").?.getInteger("tensor_count").? > 0);
            try std.testing.expect(val.get("summary").?.get("path") == null);
        },
        .err => return error.TestUnexpectedResult,
    }

    // Plan validates and returns compact summary without creating the output.
    const dst_path = try pipeline.pathJoin(alloc, out_root, "planned");
    defer alloc.free(dst_path);
    const recipe_text = try std.fmt.allocPrint(
        alloc,
        "{{\"recipe\":{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"devices\":[\"cpu\"],\"qad\":false,\"verify\":false,\"allow_nonproduction\":true}}}}}}",
        .{ model_dir, dst_path },
    );
    defer alloc.free(recipe_text);
    var plan_args = try testParse(alloc, recipe_text);
    defer plan_args.deinit(alloc);
    var plan_outcome = server.callTool(alloc, "hi2_plan", &plan_args);
    switch (plan_outcome) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("nearest", val.get("summary").?.getString("rounding").?);
            try std.testing.expectEqualStrings("not_measured", val.get("summary").?.getString("native_runtime").?);
            try std.testing.expect(std.mem.startsWith(u8, val.get("output_ids").?.array[0].asString().?, "output:"));
        },
        .err => return error.TestUnexpectedResult,
    }
    try std.testing.expect(!(try pipeline.pathIsDir(io, alloc, dst_path)));

    // Unknown argument and root escape produce mapped tool errors.
    var bad_args = try testParse(alloc, "{\"path\":\"/models/tiny\",\"shell\":\"x\"}");
    defer bad_args.deinit(alloc);
    const bad_outcome = server.callTool(alloc, "hi2_inspect", &bad_args);
    try std.testing.expect(bad_outcome == .err);
    try std.testing.expectEqualStrings("invalid_request", bad_outcome.err.code);
    var escape_args = try testParse(alloc, "{\"path\":\"/etc\"}");
    defer escape_args.deinit(alloc);
    const escape_outcome = server.callTool(alloc, "hi2_inspect", &escape_args);
    try std.testing.expect(escape_outcome == .err);
    try std.testing.expectEqualStrings("path_escape", escape_outcome.err.code);

    // Validate submission and idempotency.
    const validate_text = try std.fmt.allocPrint(
        alloc,
        "{{\"path\":\"{s}\",\"idempotency_key\":\"validate-once\"}}",
        .{artifact_dir},
    );
    defer alloc.free(validate_text);
    var validate_args = try testParse(alloc, validate_text);
    defer validate_args.deinit(alloc);
    var validate_outcome = server.callTool(alloc, "hi2_validate", &validate_args);
    const first_job = switch (validate_outcome) {
        .ok => |*val| blk: {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("queued", val.getString("state").?);
            try std.testing.expectEqualStrings("validate", val.getString("operation").?);
            const refs = val.get("resources").?.array;
            try std.testing.expectEqual(@as(usize, 3), refs.len);
            try std.testing.expectEqualStrings("status", refs[0].getString("name").?);
            try std.testing.expect(std.mem.startsWith(u8, refs[0].getString("uri").?, "hi2://jobs/job_"));
            break :blk try alloc.dupe(u8, val.getString("job_id").?);
        },
        .err => return error.TestUnexpectedResult,
    };
    defer alloc.free(first_job);

    var replay_outcome = server.callTool(alloc, "hi2_validate", &validate_args);
    switch (replay_outcome) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings(first_job, val.getString("job_id").?);
        },
        .err => return error.TestUnexpectedResult,
    }

    const conflict_text = try std.fmt.allocPrint(
        alloc,
        "{{\"path\":\"{s}\",\"idempotency_key\":\"validate-once\"}}",
        .{other_artifact},
    );
    defer alloc.free(conflict_text);
    var conflict_args = try testParse(alloc, conflict_text);
    defer conflict_args.deinit(alloc);
    const conflict_outcome = server.callTool(alloc, "hi2_validate", &conflict_args);
    try std.testing.expect(conflict_outcome == .err);
    try std.testing.expectEqualStrings("invalid_request", conflict_outcome.err.code);

    // Quantize submission with idempotent replay and rejection before job creation.
    const q_args_text = try std.fmt.allocPrint(
        alloc,
        "{{\"recipe\":{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"devices\":[\"cpu\"],\"qad\":false,\"verify\":false,\"allow_nonproduction\":true}}}},\"idempotency_key\":\"quantize-once\"}}",
        .{ model_dir, dst_path },
    );
    defer alloc.free(q_args_text);
    var q_args = try testParse(alloc, q_args_text);
    defer q_args.deinit(alloc);
    var q_outcome = server.callTool(alloc, "hi2_quantize", &q_args);
    const q_job = switch (q_outcome) {
        .ok => |*val| blk: {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("quantize", val.getString("operation").?);
            try std.testing.expectEqualStrings("queued", val.getString("state").?);
            break :blk try alloc.dupe(u8, val.getString("job_id").?);
        },
        .err => |e| {
            std.debug.print("quantize error: {s}: {s}\n", .{ e.code, e.message });
            return error.TestUnexpectedResult;
        },
    };
    defer alloc.free(q_job);
    var q_replay = server.callTool(alloc, "hi2_quantize", &q_args);
    switch (q_replay) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings(q_job, val.getString("job_id").?);
        },
        .err => return error.TestUnexpectedResult,
    }

    var q_done = try testWaitJobTerminal(alloc, io, &store, q_job);
    defer q_done.deinit(alloc);
    try std.testing.expectEqualStrings("succeeded", q_done.getString("state").?);
    try std.testing.expectEqual(@as(i64, 1), q_done.get("result").?.getInteger("quantized_layers").?);
    try std.testing.expect(q_done.get("result").?.getFloat("actual_quant_bpw").? > 0.0);
    const q_status_text = try std.fmt.allocPrint(alloc, "{{\"job_id\":\"{s}\"}}", .{q_job});
    defer alloc.free(q_status_text);
    var q_status_args = try testParse(alloc, q_status_text);
    defer q_status_args.deinit(alloc);
    var q_status_outcome = server.callTool(alloc, "hi2_status", &q_status_args);
    switch (q_status_outcome) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("succeeded", val.getString("state").?);
            try std.testing.expectEqual(@as(i64, 1), val.get("result").?.getInteger("quantized_layers").?);
            try std.testing.expect(val.get("result").?.getFloat("actual_quant_bpw").? > 0.0);
        },
        .err => return error.TestUnexpectedResult,
    }

    // Status and cancellation through tools.
    const status_text = try std.fmt.allocPrint(alloc, "{{\"job_id\":\"{s}\"}}", .{first_job});
    defer alloc.free(status_text);
    var status_args = try testParse(alloc, status_text);
    defer status_args.deinit(alloc);
    var status_outcome = server.callTool(alloc, "hi2_status", &status_args);
    switch (status_outcome) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings(first_job, val.getString("job_id").?);
            try std.testing.expectEqualStrings("queued", val.getString("state").?);
        },
        .err => return error.TestUnexpectedResult,
    }
    var cancel_outcome = server.callTool(alloc, "hi2_cancel", &status_args);
    switch (cancel_outcome) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("cancelled", val.getString("state").?);
            try std.testing.expectEqualStrings("cancelled", val.getString("cancellation").?);
        },
        .err => return error.TestUnexpectedResult,
    }
    var cancel_again = server.callTool(alloc, "hi2_cancel", &status_args);
    switch (cancel_again) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("cancelled", val.getString("state").?);
            try std.testing.expectEqualStrings("cancelled", val.getString("cancellation").?);
        },
        .err => return error.TestUnexpectedResult,
    }
    const unknown_text = try std.fmt.allocPrint(alloc, "{{\"job_id\":\"job_{s}\"}}", .{"00000000000000000000000000000000"});
    defer alloc.free(unknown_text);
    var unknown_args = try testParse(alloc, unknown_text);
    defer unknown_args.deinit(alloc);
    const unknown_outcome = server.callTool(alloc, "hi2_status", &unknown_args);
    try std.testing.expect(unknown_outcome == .err);
    try std.testing.expectEqualStrings("unknown_job", unknown_outcome.err.code);

    // Resource naming, bounded pages, and task listing/detail.
    const status_uri = try jobResourceUri(alloc, q_job, "status");
    defer alloc.free(status_uri);
    const status_json_text = try server.readResource(alloc, status_uri);
    defer alloc.free(status_json_text);
    var status_json = try pipeline.parseJson(alloc, status_json_text);
    defer status_json.deinit(alloc);
    try std.testing.expectEqualStrings(q_job, status_json.getString("job_id").?);

    const events_uri = try std.fmt.allocPrint(alloc, "hi2://jobs/{s}/events?cursor=0&limit=10", .{q_job});
    defer alloc.free(events_uri);
    const events_json_text = try server.readResource(alloc, events_uri);
    defer alloc.free(events_json_text);
    var events_json = try pipeline.parseJson(alloc, events_json_text);
    defer events_json.deinit(alloc);
    try std.testing.expectEqualStrings(q_job, events_json.getString("job_id").?);
    try std.testing.expectEqual(@as(i64, 0), events_json.getInteger("cursor").?);
    const queued_events = events_json.get("events").?.array;
    try std.testing.expect(queued_events.len >= 1);
    try std.testing.expectEqualStrings("queued", queued_events[0].getString("status").?);
    try std.testing.expectEqual(queued_events[queued_events.len - 1].getInteger("cursor").?, events_json.getInteger("next_cursor").?);

    const log_uri = try jobResourceUri(alloc, q_job, "log");
    defer alloc.free(log_uri);
    const log_text = try server.readResource(alloc, log_uri);
    defer alloc.free(log_text);
    var log_json = try pipeline.parseJson(alloc, log_text);
    defer log_json.deinit(alloc);
    try std.testing.expect(log_json.get("available") == null);
    try std.testing.expectEqualStrings("", log_json.getString("data").?);
    try std.testing.expect(log_json.getBool("eof").?);

    const manifest_path = try pipeline.pathJoin(alloc, artifact_dir, "hi2_run.json");
    defer alloc.free(manifest_path);
    try testWriteFile(io, manifest_path, "{\"schema_version\":1}");
    const artifact_id = try policy.register(alloc, "artifact", artifact_dir);
    defer alloc.free(artifact_id);
    const support_uri = try artifactResourceUri(alloc, artifact_id, "support");
    defer alloc.free(support_uri);
    const support_text = try server.readResource(alloc, support_uri);
    defer alloc.free(support_text);
    var support_json = try pipeline.parseJson(alloc, support_text);
    defer support_json.deinit(alloc);
    const evidence_names = support_json.get("evidence").?.array;
    try std.testing.expectEqual(@as(usize, 1), evidence_names.len);
    try std.testing.expectEqualStrings("manifest", evidence_names[0].asString().?);
    const missing_report_uri = try artifactResourceUri(alloc, artifact_id, "report");
    defer alloc.free(missing_report_uri);
    const denied_report = try server.readResourceOutcome(alloc, missing_report_uri);
    try std.testing.expect(denied_report == .denied);
    try std.testing.expectEqual(RESOURCE_DENIED_MESSAGE, denied_report.denied.message);

    var tasks = server.tasks();
    const no_ext_ctx = TaskClientContext{ .protocol_version = PROTOCOL_VERSION, .tasks_extension = false };
    const ok_ctx = TaskClientContext{ .protocol_version = PROTOCOL_VERSION, .tasks_extension = true };
    const no_ext_get = try tasks.get(alloc, no_ext_ctx, q_job);
    switch (no_ext_get) {
        .ok => return error.TestUnexpectedResult,
        .err => |e| {
            try std.testing.expectEqual(MISSING_REQUIRED_CLIENT_CAPABILITY, e.code);
            try std.testing.expectEqualStrings(EXTENSION_ID, e.required_extension.?);
        },
    }
    var get_outcome = try tasks.get(alloc, ok_ctx, first_job);
    switch (get_outcome) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("complete", val.getString("resultType").?);
            try std.testing.expectEqualStrings(first_job, val.getString("taskId").?);
            try std.testing.expectEqualStrings("cancelled", val.getString("status").?);
            try std.testing.expect(val.get("ttlMs") != null and val.get("ttlMs").?.isNull());
            try std.testing.expectEqual(@as(i64, 1000), val.getInteger("pollIntervalMs").?);
            try std.testing.expect(val.get("result") == null);
            const created = val.getString("createdAt").?;
            try std.testing.expect(std.mem.endsWith(u8, created, "+00:00"));
        },
        .err => return error.TestUnexpectedResult,
    }

    var list_json = try tasks.list(alloc);
    defer list_json.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 2), list_json.array.len);

    var q_get = try tasks.get(alloc, ok_ctx, q_job);
    switch (q_get) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("complete", val.getString("resultType").?);
            try std.testing.expectEqualStrings("completed", val.getString("status").?);
            const result = val.get("result") orelse return error.TestUnexpectedResult;
            try std.testing.expect(!result.getBool("isError").?);
            const structured = result.get("structuredContent").?;
            try std.testing.expectEqualStrings("succeeded", structured.getString("state").?);
            try std.testing.expectEqual(@as(i64, 1), structured.get("result").?.getInteger("quantized_layers").?);
        },
        .err => return error.TestUnexpectedResult,
    }
    var cancel_tasks = try tasks.cancel(alloc, ok_ctx, q_job);
    switch (cancel_tasks) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("complete", val.getString("resultType").?);
        },
        .err => return error.TestUnexpectedResult,
    }
    var update_outcome = try tasks.update(alloc, ok_ctx, q_job, null);
    switch (update_outcome) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("complete", val.getString("resultType").?);
        },
        .err => return error.TestUnexpectedResult,
    }
    const invalid_task = try tasks.get(alloc, ok_ctx, "job_../../bad");
    switch (invalid_task) {
        .ok => return error.TestUnexpectedResult,
        .err => |e| {
            try std.testing.expectEqual(INVALID_PARAMS, e.code);
        },
    }

    // Tool intercept converts only task-enabled tools for capable clients.
    var ordinary = try testParse(alloc, "{\"job_id\":\"job_00000000000000000000000000000000\",\"state\":\"queued\"}");
    defer ordinary.deinit(alloc);
    const intercept_ordinary = try tasks.interceptToolCall(
        alloc,
        TaskClientContext{ .protocol_version = PROTOCOL_VERSION, .tasks_extension = true },
        "hi2_status",
        &ordinary,
    );
    try std.testing.expect(intercept_ordinary == .ordinary);
    const intercept_wrong_proto = try tasks.interceptToolCall(
        alloc,
        TaskClientContext{ .protocol_version = "2025-06-18", .tasks_extension = true },
        "hi2_quantize",
        &ordinary,
    );
    try std.testing.expect(intercept_wrong_proto == .ordinary);
    const intercept_text = try std.fmt.allocPrint(alloc, "{{\"job_id\":\"{s}\"}}", .{q_job});
    defer alloc.free(intercept_text);
    var intercept_args = try testParse(alloc, intercept_text);
    defer intercept_args.deinit(alloc);
    var intercept_task = try tasks.interceptToolCall(
        alloc,
        ok_ctx,
        "hi2_quantize",
        &intercept_args,
    );
    switch (intercept_task) {
        .ordinary => return error.TestUnexpectedResult,
        .err => return error.TestUnexpectedResult,
        .task => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("task", val.getString("resultType").?);
            try std.testing.expectEqualStrings(q_job, val.getString("taskId").?);
            try std.testing.expectEqualStrings("completed", val.getString("status").?);
            try std.testing.expect(val.get("result") == null);
        },
    }
}

test "resource parsing dispatch and bounded file pages" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const first_id = "job_0123456789abcdef0123456789abcdef";
    const artifact_id = "artifact:0123456789abcdef0123456789abcdef";

    const status_uri = try jobResourceUri(alloc, first_id, "status");
    defer alloc.free(status_uri);
    try std.testing.expectEqualStrings("hi2://jobs/job_0123456789abcdef0123456789abcdef/status", status_uri);
    const status_route = try parseResourceUri(status_uri);
    try std.testing.expectEqualStrings(first_id, status_route.job.job_id);
    try std.testing.expectEqual(@as(@TypeOf(status_route.job.kind), .status), status_route.job.kind);

    const events_uri = try std.fmt.allocPrint(alloc, "hi2://jobs/{s}/events?cursor=2&limit=3", .{first_id});
    defer alloc.free(events_uri);
    const events_route = try parseResourceUri(events_uri);
    try std.testing.expectEqual(@as(i64, 2), events_route.job.cursor);
    try std.testing.expectEqual(@as(i64, 3), events_route.job.limit);

    const artifact_uri = try artifactResourceUri(alloc, artifact_id, "report");
    defer alloc.free(artifact_uri);
    const artifact_route = try parseResourceUri(artifact_uri);
    try std.testing.expectEqualStrings("report", artifact_route.artifact.kind);

    for ([_][]const u8{
        "hi2://jobs/../../secret/log",
        "hi2://jobs/job_00000000000000000000000000000000/status?cursor=1",
        "hi2://artifacts/../../secret/report",
        "hi2://artifacts/artifact:00000000000000000000000000000000/config.json",
        "hi2://artifacts/artifact:00000000000000000000000000000000/%2e%2e%2fsecret.txt",
        "file:///etc/passwd",
    }) |bad_uri| {
        try std.testing.expectError(error.InvalidResource, parseResourceUri(bad_uri));
    }
    try std.testing.expectError(error.InvalidPageBounds, parseResourceUri("hi2://jobs/job_00000000000000000000000000000000/log?limit=0"));
    try std.testing.expectError(error.InvalidPageBounds, parseResourceUri("hi2://jobs/job_00000000000000000000000000000000/log?limit=16385"));
    try std.testing.expectError(error.InvalidPageBounds, parseResourceUri("hi2://jobs/job_00000000000000000000000000000000/events?limit=17"));
    try std.testing.expectError(error.InvalidPageBounds, parseResourceUri("hi2://jobs/job_00000000000000000000000000000000/log?cursor=9007199254740992"));

    // Binary page offsets and base64 round trip.
    const dir = try pipeline.pathJoin(alloc, root, "job");
    defer alloc.free(dir);
    try std.Io.Dir.cwd().createDirPath(io, dir);
    const contents = "\x00\xff\xe2\x82\xac\r\n";
    const file_path = try pipeline.pathJoin(alloc, dir, "worker.log");
    defer alloc.free(file_path);
    try testWriteFile(io, file_path, contents);
    var cursor: i64 = 0;
    var joined = std.ArrayList(u8).empty;
    defer joined.deinit(alloc);
    while (cursor < contents.len) {
        var page = try filePage(alloc, io, dir, "worker.log", cursor, 2);
        defer page.deinit(alloc);
        try std.testing.expectEqualStrings("base64", page.getString("encoding").?);
        const encoded = page.getString("data").?;
        const dec_len = std.base64.standard.Decoder.calcSizeForSlice(encoded) catch return error.TestUnexpectedResult;
        const decoded = try alloc.alloc(u8, dec_len);
        defer alloc.free(decoded);
        std.base64.standard.Decoder.decode(decoded, encoded) catch return error.TestUnexpectedResult;
        try joined.appendSlice(alloc, decoded);
        try std.testing.expectEqual(cursor, page.getInteger("cursor").?);
        try std.testing.expectEqual(cursor + @as(i64, @intCast(decoded.len)), page.getInteger("next_cursor").?);
        try std.testing.expectEqual(@as(i64, @intCast(contents.len)), page.getInteger("size_bytes").?);
        try std.testing.expectEqual(cursor + @as(i64, @intCast(decoded.len)) >= contents.len, page.getBool("eof").?);
        cursor = page.getInteger("next_cursor").?;
    }
    try std.testing.expectEqualStrings(contents, joined.items);

    // Out-of-range offset is eof with empty data.
    var tail = try filePage(alloc, io, dir, "worker.log", @intCast(contents.len + 5), MAX_PAGE_BYTES);
    defer tail.deinit(alloc);
    try std.testing.expectEqualStrings("", tail.getString("data").?);
    try std.testing.expect(tail.getBool("eof").?);
    try std.testing.expectError(error.InvalidPageBounds, filePage(alloc, io, root, "worker.log", 0, 0));

    // Aliased, nonregular, and symlink-parent resources are denied.
    const external_path = try pipeline.pathJoin(alloc, root, "external.log");
    defer alloc.free(external_path);
    try testWriteFile(io, external_path, "secret");
    const link_path = try pipeline.pathJoin(alloc, dir, "link.log");
    defer alloc.free(link_path);
    try std.Io.Dir.symLinkAbsolute(io, external_path, link_path, .{});
    try std.testing.expectError(error.InvalidResource, filePage(alloc, io, dir, "link.log", 0, 16));
    const hard_path = try pipeline.pathJoin(alloc, dir, "hard.log");
    defer alloc.free(hard_path);
    try std.Io.Dir.hardLink(.cwd(), external_path, .cwd(), hard_path, io, .{});
    try std.testing.expectError(error.InvalidResource, filePage(alloc, io, dir, "hard.log", 0, 16));
    try std.testing.expectError(error.FileNotFound, filePage(alloc, io, dir, "missing-file.log", 0, 16));
    const alias = try pipeline.pathJoin(alloc, root, "job-alias");
    defer alloc.free(alias);
    try std.Io.Dir.symLinkAbsolute(io, dir, alias, .{ .is_directory = true });
    try std.testing.expectError(error.InvalidResource, filePage(alloc, io, alias, "worker.log", 0, 16));
}

const TestTaskDispatch = struct {
    fn succeed(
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
        errdefer {
            var tmp = JsonValue{ .object = result };
            tmp.deinit(allocator);
        }
        try pipeline.jsonObjectPutString(allocator, &result, "status", "validated");
        return .{ .object = result };
    }

    fn fail(
        _: ?*anyopaque,
        _: std.mem.Allocator,
        _: std.Io,
        _: *JobStore,
        _: []const u8,
        _: []const u8,
        _: *const JsonValue,
        _: *Progress,
    ) anyerror!JsonValue {
        return error.TestWorkerFailure;
    }
};

test "task detail projects terminal jobs to shared tool handles" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const out_root = try pipeline.pathJoin(alloc, root, "outputs");
    defer alloc.free(out_root);
    const state_root = try pipeline.pathJoin(alloc, root, "state");
    defer alloc.free(state_root);
    const artifact_dir = try pipeline.pathJoin(alloc, out_root, "artifact");
    defer alloc.free(artifact_dir);
    const other_artifact = try pipeline.pathJoin(alloc, out_root, "other-artifact");
    defer alloc.free(other_artifact);
    try std.Io.Dir.cwd().createDirPath(io, artifact_dir);
    try std.Io.Dir.cwd().createDirPath(io, other_artifact);
    const marker = try pipeline.pathJoin(alloc, artifact_dir, "readme.txt");
    defer alloc.free(marker);
    try testWriteFile(io, marker, "artifact");

    var policy = try WorkspacePolicy.init(alloc, io, &.{}, &.{}, &.{out_root}, state_root);
    defer policy.deinit();
    const jobs_root = try pipeline.pathJoin(alloc, state_root, "jobs");
    defer alloc.free(jobs_root);
    var store = try JobStore.init(alloc, io, jobs_root);
    defer store.deinit();
    var server = try McpServer.init(alloc, io, &policy, &store, .{});
    var tasks = server.tasks();
    const ok_ctx = TaskClientContext{ .protocol_version = PROTOCOL_VERSION, .tasks_extension = true };

    var job_ids: [2][]u8 = undefined;
    var job_count: usize = 0;
    defer {
        for (job_ids[0..job_count]) |id| alloc.free(id);
    }

    const paths = [_][]const u8{ artifact_dir, other_artifact };
    const keys = [_][]const u8{ "task-done", "task-failed" };
    for (paths, keys, 0..) |path, key, index| {
        const args_text = try std.fmt.allocPrint(alloc, "{{\"path\":\"{s}\",\"idempotency_key\":\"{s}\"}}", .{ path, key });
        defer alloc.free(args_text);
        var args = try testParse(alloc, args_text);
        defer args.deinit(alloc);
        var outcome = server.callTool(alloc, "hi2_validate", &args);
        const job_id = switch (outcome) {
            .ok => |*val| blk: {
                defer val.deinit(alloc);
                break :blk try alloc.dupe(u8, val.getString("job_id").?);
            },
            .err => return error.TestUnexpectedResult,
        };
        job_ids[job_count] = job_id;
        job_count += 1;
        const dispatcher = if (index == 0)
            pipeline.JobDispatcher{ .dispatch = TestTaskDispatch.succeed }
        else
            pipeline.JobDispatcher{ .dispatch = TestTaskDispatch.fail };
        const code = try pipeline.superviseJob(&store, alloc, io, job_id, dispatcher, .{});
        try std.testing.expectEqual(@as(i64, 0), code);
    }

    var done = try tasks.get(alloc, ok_ctx, job_ids[0]);
    switch (done) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("complete", val.getString("resultType").?);
            try std.testing.expectEqualStrings("completed", val.getString("status").?);
            try std.testing.expectEqualStrings("Job succeeded.", val.getString("statusMessage").?);
            const result = val.get("result") orelse return error.TestUnexpectedResult;
            try std.testing.expectEqualStrings("complete", result.getString("resultType").?);
            try std.testing.expect(!result.getBool("isError").?);
            const structured = result.get("structuredContent").?;
            try std.testing.expectEqualStrings("succeeded", structured.getString("state").?);
            try std.testing.expectEqualStrings("validated", structured.get("result").?.getString("status").?);
            const content = result.get("content").?.array;
            try std.testing.expectEqual(@as(usize, 1), content.len);
            try std.testing.expectEqualStrings("text", content[0].getString("type").?);
            var text_doc = try pipeline.parseJson(alloc, content[0].getString("text").?);
            defer text_doc.deinit(alloc);
            try std.testing.expectEqualStrings(job_ids[0], text_doc.getString("job_id").?);
            try std.testing.expectEqualStrings("succeeded", text_doc.getString("state").?);
        },
        .err => return error.TestUnexpectedResult,
    }

    var failed = try tasks.get(alloc, ok_ctx, job_ids[1]);
    switch (failed) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("completed", val.getString("status").?);
            const result = val.get("result").?;
            try std.testing.expect(result.getBool("isError").?);
            const structured = result.get("structuredContent").?;
            try std.testing.expectEqualStrings("failed", structured.getString("state").?);
            try std.testing.expect(structured.get("error") != null and !structured.get("error").?.isNull());
        },
        .err => return error.TestUnexpectedResult,
    }

    var listed = try tasks.list(alloc);
    defer listed.deinit(alloc);
    const items = listed.array;
    try std.testing.expectEqual(@as(usize, 2), items.len);
    try std.testing.expectEqualStrings("complete", items[0].getString("resultType").?);
    try std.testing.expectEqualStrings("completed", items[0].getString("status").?);
}

test "evaluate tool resolves provenance and rejects untrusted manifest paths" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const model_root = try pipeline.pathJoin(alloc, root, "models");
    defer alloc.free(model_root);
    const model_dir = try pipeline.pathJoin(alloc, model_root, "tiny");
    defer alloc.free(model_dir);
    const calib_root = try pipeline.pathJoin(alloc, root, "calib");
    defer alloc.free(calib_root);
    const out_root = try pipeline.pathJoin(alloc, root, "outputs");
    defer alloc.free(out_root);
    const state_root = try pipeline.pathJoin(alloc, root, "state");
    defer alloc.free(state_root);
    const artifact_dir = try pipeline.pathJoin(alloc, out_root, "artifact");
    defer alloc.free(artifact_dir);
    const bad_artifact = try pipeline.pathJoin(alloc, out_root, "bad-artifact");
    defer alloc.free(bad_artifact);
    try testMakeTinyModel(alloc, io, model_dir);
    try std.Io.Dir.cwd().createDirPath(io, calib_root);
    try std.Io.Dir.cwd().createDirPath(io, artifact_dir);
    try std.Io.Dir.cwd().createDirPath(io, bad_artifact);
    const text_path = try pipeline.pathJoin(alloc, calib_root, "eval.txt");
    defer alloc.free(text_path);
    try testWriteFile(io, text_path, "evaluation text");
    const good_manifest = try pipeline.pathJoin(alloc, artifact_dir, "hi2_run.json");
    defer alloc.free(good_manifest);
    const good_manifest_text = try std.fmt.allocPrint(
        alloc,
        "{{\"schema_version\":1,\"calibration\":{{\"paths\":[{{\"path\":\"{s}\"}}]}}}}",
        .{text_path},
    );
    defer alloc.free(good_manifest_text);
    try testWriteFile(io, good_manifest, good_manifest_text);
    const bad_manifest = try pipeline.pathJoin(alloc, bad_artifact, "hi2_run.json");
    defer alloc.free(bad_manifest);
    const bad_manifest_text = try std.fmt.allocPrint(
        alloc,
        "{{\"schema_version\":1,\"calibration\":{{\"paths\":[{{\"path\":\"{s}\"}}]}}}}",
        .{model_dir},
    );
    defer alloc.free(bad_manifest_text);
    try testWriteFile(io, bad_manifest, bad_manifest_text);

    var policy = try WorkspacePolicy.init(alloc, io, &.{model_root}, &.{calib_root}, &.{out_root}, state_root);
    defer policy.deinit();
    const jobs_root = try pipeline.pathJoin(alloc, state_root, "jobs");
    defer alloc.free(jobs_root);
    var store = try JobStore.init(alloc, io, jobs_root);
    defer store.deinit();
    var server = try McpServer.init(alloc, io, &policy, &store, .{});

    const args_text = try std.fmt.allocPrint(
        alloc,
        "{{\"request\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"text\":\"{s}\",\"excluded\":[\"{s}\"],\"max_kld\":0,\"max_ppl_ratio\":1.5,\"samples\":2,\"seq_len\":8,\"device\":\"cpu\",\"dtype\":\"float32\"}},\"idempotency_key\":\"eval-once\"}}",
        .{ model_dir, artifact_dir, text_path, text_path },
    );
    defer alloc.free(args_text);
    var args = try testParse(alloc, args_text);
    defer args.deinit(alloc);
    var outcome = server.callTool(alloc, "hi2_evaluate", &args);
    const eval_job = switch (outcome) {
        .ok => |*val| blk: {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("queued", val.getString("state").?);
            try std.testing.expectEqualStrings("quality", val.getString("operation").?);
            try std.testing.expectEqual(@as(usize, 3), val.get("resources").?.array.len);
            break :blk try alloc.dupe(u8, val.getString("job_id").?);
        },
        .err => return error.TestUnexpectedResult,
    };
    defer alloc.free(eval_job);

    var replay = server.callTool(alloc, "hi2_evaluate", &args);
    switch (replay) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings(eval_job, val.getString("job_id").?);
        },
        .err => return error.TestUnexpectedResult,
    }

    const bad_args_text = try std.fmt.allocPrint(
        alloc,
        "{{\"request\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"text\":\"{s}\"}},\"idempotency_key\":\"eval-bad\"}}",
        .{ model_dir, bad_artifact, text_path },
    );
    defer alloc.free(bad_args_text);
    var bad_args = try testParse(alloc, bad_args_text);
    defer bad_args.deinit(alloc);
    const bad_outcome = server.callTool(alloc, "hi2_evaluate", &bad_args);
    try std.testing.expect(bad_outcome == .err);
    try std.testing.expectEqualStrings("path_escape", bad_outcome.err.code);
}

test "json-rpc session serves initialize tools resources and jobs over stdio framing" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const model_root = try pipeline.pathJoin(alloc, root, "models");
    defer alloc.free(model_root);
    const model_dir = try pipeline.pathJoin(alloc, model_root, "tiny");
    defer alloc.free(model_dir);
    const out_root = try pipeline.pathJoin(alloc, root, "outputs");
    defer alloc.free(out_root);
    const state_root = try pipeline.pathJoin(alloc, root, "state");
    defer alloc.free(state_root);
    try testMakeTinyModel(alloc, io, model_dir);
    try std.Io.Dir.cwd().createDirPath(io, out_root);
    var policy = try WorkspacePolicy.init(alloc, io, &.{model_root}, &[_][]const u8{}, &.{out_root}, state_root);
    defer policy.deinit();
    const jobs_root = try pipeline.pathJoin(alloc, state_root, "jobs");
    defer alloc.free(jobs_root);
    var store = try JobStore.init(alloc, io, jobs_root);
    defer store.deinit();
    var server = try McpServer.init(alloc, io, &policy, &store, .{});
    var session = JsonRpcSession.init(&server);

    {
        const line = (try session.handleLine(
            alloc,
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2026-07-28\",\"capabilities\":{},\"clientInfo\":{\"name\":\"test\",\"version\":\"0\"}}}",
        )).?;
        defer alloc.free(line);
        var doc = try pipeline.parseJson(alloc, line);
        defer doc.deinit(alloc);
        try std.testing.expectEqualStrings("2.0", doc.getString("jsonrpc").?);
        try std.testing.expectEqual(@as(i64, 1), doc.getInteger("id").?);
        const result = doc.get("result").?;
        try std.testing.expectEqualStrings(PROTOCOL_VERSION, result.getString("protocolVersion").?);
        try std.testing.expect(result.get("capabilities").?.get("tools") != null);
        try std.testing.expect(result.get("capabilities").?.get("resources") != null);
        try std.testing.expectEqualStrings(SERVER_NAME, result.get("serverInfo").?.getString("name").?);
        try std.testing.expect(session.initialized);
    }

    try std.testing.expect(try session.handleLine(
        alloc,
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}",
    ) == null);

    {
        const line = (try session.handleLine(alloc, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}")).?;
        defer alloc.free(line);
        var doc = try pipeline.parseJson(alloc, line);
        defer doc.deinit(alloc);
        try std.testing.expectEqual(@as(i64, 2), doc.getInteger("id").?);
        try std.testing.expect(doc.get("result").?.* == .object);
    }

    {
        const line = (try session.handleLine(alloc, "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/list\"}")).?;
        defer alloc.free(line);
        var doc = try pipeline.parseJson(alloc, line);
        defer doc.deinit(alloc);
        const tools = doc.get("result").?.get("tools").?.array;
        try std.testing.expectEqual(@as(usize, 9), tools.len);
        const expected = [_][]const u8{
            "hi2_inspect",
            "hi2_plan",
            "hi2_quantize",
            "hi2_qad",
            "hi2_evaluate",
            "hi2_status",
            "hi2_cancel",
            "hi2_validate",
            "hi2_portable",
        };
        for (expected) |name| {
            var found = false;
            for (tools) |tool| {
                if (std.mem.eql(u8, tool.getString("name").?, name)) {
                    found = true;
                    break;
                }
            }
            try std.testing.expect(found);
        }
        for (tools) |tool| {
            const schema = tool.get("inputSchema").?;
            try std.testing.expectEqualStrings("object", schema.getString("type").?);
            try std.testing.expect(schema.get("properties") != null);
            try std.testing.expect(schema.get("required") != null);
        }
    }

    {
        const line = try std.fmt.allocPrint(
            alloc,
            "{{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{{\"name\":\"hi2_inspect\",\"arguments\":{{\"path\":\"{s}\"}}}}}}",
            .{model_dir},
        );
        defer alloc.free(line);
        const response = (try session.handleLine(alloc, line)).?;
        defer alloc.free(response);
        var doc = try pipeline.parseJson(alloc, response);
        defer doc.deinit(alloc);
        const result = doc.get("result").?;
        try std.testing.expect(!result.getBool("isError").?);
        const content = result.get("content").?.array;
        try std.testing.expectEqual(@as(usize, 1), content.len);
        try std.testing.expectEqualStrings("text", content[0].getString("type").?);
        try std.testing.expect(content[0].getString("text").?.len > 0);
        const structured = result.get("structuredContent").?;
        try std.testing.expect(std.mem.startsWith(u8, structured.getString("resource_id").?, "model:"));
        try std.testing.expect(structured.get("summary").?.getInteger("tensor_count").? > 0);
    }

    {
        const response = (try session.handleLine(
            alloc,
            "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"hi2_nope\",\"arguments\":{}}}",
        )).?;
        defer alloc.free(response);
        var doc = try pipeline.parseJson(alloc, response);
        defer doc.deinit(alloc);
        try std.testing.expect(doc.get("error") != null);
        try std.testing.expectEqual(@as(i64, INVALID_PARAMS), doc.get("error").?.getInteger("code").?);
    }

    {
        const response = (try session.handleLine(
            alloc,
            "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"hi2_inspect\",\"arguments\":{\"path\":\"/etc\"}}}",
        )).?;
        defer alloc.free(response);
        var doc = try pipeline.parseJson(alloc, response);
        defer doc.deinit(alloc);
        const result = doc.get("result").?;
        try std.testing.expect(result.getBool("isError").?);
        try std.testing.expectEqualStrings("path_escape", result.get("structuredContent").?.getString("code").?);
        try std.testing.expect(result.get("content").?.array[0].getString("text").?.len > 0);
    }

    const dst = try pipeline.pathJoin(alloc, out_root, "planned");
    defer alloc.free(dst);
    var job_id: []u8 = undefined;
    {
        const line = try std.fmt.allocPrint(
            alloc,
            "{{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{{\"name\":\"hi2_quantize\",\"arguments\":{{\"recipe\":{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"devices\":[\"cpu\"],\"qad\":false,\"verify\":false,\"allow_nonproduction\":true}}}},\"idempotency_key\":\"rpc-q\"}}}}}}",
            .{ model_dir, dst },
        );
        defer alloc.free(line);
        const response = (try session.handleLine(alloc, line)).?;
        defer alloc.free(response);
        var doc = try pipeline.parseJson(alloc, response);
        defer doc.deinit(alloc);
        const result = doc.get("result").?;
        try std.testing.expect(!result.getBool("isError").?);
        const structured = result.get("structuredContent").?;
        try std.testing.expectEqualStrings("queued", structured.getString("state").?);
        try std.testing.expectEqualStrings("quantize", structured.getString("operation").?);
        try std.testing.expect(std.mem.startsWith(u8, structured.getString("job_id").?, "job_"));
        job_id = try alloc.dupe(u8, structured.getString("job_id").?);
    }
    defer alloc.free(job_id);

    var done = try testWaitJobTerminal(alloc, io, &store, job_id);
    defer done.deinit(alloc);
    try std.testing.expectEqualStrings("succeeded", done.getString("state").?);
    try std.testing.expectEqual(@as(i64, 1), done.get("result").?.getInteger("quantized_layers").?);

    {
        const response = (try session.handleLine(alloc, "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"resources/list\"}")).?;
        defer alloc.free(response);
        var doc = try pipeline.parseJson(alloc, response);
        defer doc.deinit(alloc);
        const resources = doc.get("result").?.get("resources").?.array;
        try std.testing.expectEqual(@as(usize, 3), resources.len);
        for ([_][]const u8{ "status", "events", "log" }) |kind| {
            const expected_uri = try std.fmt.allocPrint(alloc, "hi2://jobs/{s}/{s}", .{ job_id, kind });
            defer alloc.free(expected_uri);
            var found = false;
            for (resources) |resource| {
                if (std.mem.eql(u8, resource.getString("uri").?, expected_uri)) {
                    found = true;
                    break;
                }
            }
            try std.testing.expect(found);
        }
    }

    {
        const uri = try std.fmt.allocPrint(alloc, "hi2://jobs/{s}/status", .{job_id});
        defer alloc.free(uri);
        const line = try std.fmt.allocPrint(
            alloc,
            "{{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"resources/read\",\"params\":{{\"uri\":\"{s}\"}}}}",
            .{uri},
        );
        defer alloc.free(line);
        const response = (try session.handleLine(alloc, line)).?;
        defer alloc.free(response);
        var doc = try pipeline.parseJson(alloc, response);
        defer doc.deinit(alloc);
        const contents = doc.get("result").?.get("contents").?.array;
        try std.testing.expectEqual(@as(usize, 1), contents.len);
        try std.testing.expectEqualStrings(uri, contents[0].getString("uri").?);
        try std.testing.expectEqualStrings("application/json", contents[0].getString("mimeType").?);
        var status_doc = try pipeline.parseJson(alloc, contents[0].getString("text").?);
        defer status_doc.deinit(alloc);
        try std.testing.expectEqualStrings(job_id, status_doc.getString("job_id").?);
        try std.testing.expectEqualStrings("succeeded", status_doc.getString("state").?);
        try std.testing.expectEqual(@as(i64, 1), status_doc.get("result").?.getInteger("quantized_layers").?);
    }

    {
        const response = (try session.handleLine(
            alloc,
            "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"resources/read\",\"params\":{\"uri\":\"hi2://jobs/job_00000000000000000000000000000000/status\"}}",
        )).?;
        defer alloc.free(response);
        var doc = try pipeline.parseJson(alloc, response);
        defer doc.deinit(alloc);
        try std.testing.expect(doc.get("error") != null);
        try std.testing.expectEqualStrings(RESOURCE_DENIED_MESSAGE, doc.get("error").?.getString("message").?);
    }

    {
        const line = try std.fmt.allocPrint(
            alloc,
            "{{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{{\"name\":\"hi2_status\",\"arguments\":{{\"job_id\":\"{s}\"}}}}}}",
            .{job_id},
        );
        defer alloc.free(line);
        const response = (try session.handleLine(alloc, line)).?;
        defer alloc.free(response);
        var doc = try pipeline.parseJson(alloc, response);
        defer doc.deinit(alloc);
        const structured = doc.get("result").?.get("structuredContent").?;
        try std.testing.expectEqualStrings(job_id, structured.getString("job_id").?);
        try std.testing.expectEqualStrings("succeeded", structured.getString("state").?);
        try std.testing.expectEqual(@as(i64, 1), structured.get("result").?.getInteger("quantized_layers").?);
    }

    {
        const line = try std.fmt.allocPrint(
            alloc,
            "{{\"jsonrpc\":\"2.0\",\"id\":12,\"method\":\"tools/call\",\"params\":{{\"name\":\"hi2_cancel\",\"arguments\":{{\"job_id\":\"{s}\"}}}}}}",
            .{job_id},
        );
        defer alloc.free(line);
        const response = (try session.handleLine(alloc, line)).?;
        defer alloc.free(response);
        var doc = try pipeline.parseJson(alloc, response);
        defer doc.deinit(alloc);
        const structured = doc.get("result").?.get("structuredContent").?;
        try std.testing.expectEqualStrings(job_id, structured.getString("job_id").?);
        try std.testing.expectEqualStrings("succeeded", structured.getString("state").?);
        try std.testing.expectEqualStrings("already_finished", structured.getString("cancellation").?);
    }

    {
        const response = (try session.handleLine(alloc, "{not json")).?;
        defer alloc.free(response);
        var doc = try pipeline.parseJson(alloc, response);
        defer doc.deinit(alloc);
        try std.testing.expectEqual(@as(i64, PARSE_ERROR), doc.get("error").?.getInteger("code").?);
        try std.testing.expect(doc.get("id").?.isNull());
    }

    {
        const response = (try session.handleLine(alloc, "{\"jsonrpc\":\"2.0\",\"id\":13,\"method\":\"shutdown\"}")).?;
        defer alloc.free(response);
        var doc = try pipeline.parseJson(alloc, response);
        defer doc.deinit(alloc);
        try std.testing.expect(doc.get("result").?.* == .object);
        try std.testing.expect(session.shutdown_requested);
    }
}

test "hi2_quantize toy model executes through MCP with receipt result and manifest" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const model_root = try pipeline.pathJoin(alloc, root, "models");
    defer alloc.free(model_root);
    const model_dir = try pipeline.pathJoin(alloc, model_root, "toy");
    defer alloc.free(model_dir);
    const out_root = try pipeline.pathJoin(alloc, root, "outputs");
    defer alloc.free(out_root);
    const state_root = try pipeline.pathJoin(alloc, root, "state");
    defer alloc.free(state_root);
    try testMakeToyQuantModel(alloc, io, model_dir);
    try std.Io.Dir.cwd().createDirPath(io, out_root);
    var policy = try WorkspacePolicy.init(alloc, io, &.{model_root}, &.{}, &.{out_root}, state_root);
    defer policy.deinit();
    const jobs_root = try pipeline.pathJoin(alloc, state_root, "jobs");
    defer alloc.free(jobs_root);
    var store = try JobStore.init(alloc, io, jobs_root);
    defer store.deinit();
    var server = try McpServer.init(alloc, io, &policy, &store, .{});

    const dst = try pipeline.pathJoin(alloc, out_root, "toy-hi2");
    defer alloc.free(dst);
    const q_text = try std.fmt.allocPrint(
        alloc,
        "{{\"recipe\":{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"devices\":[\"cpu\"],\"qad\":false,\"verify\":false,\"allow_nonproduction\":true,\"target_bpw\":3.5}}}},\"idempotency_key\":\"toy-exec\"}}",
        .{ model_dir, dst },
    );
    defer alloc.free(q_text);
    var q_args = try testParse(alloc, q_text);
    defer q_args.deinit(alloc);
    var q_outcome = server.callTool(alloc, "hi2_quantize", &q_args);
    const job_id = switch (q_outcome) {
        .ok => |*val| blk: {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("queued", val.getString("state").?);
            try std.testing.expectEqualStrings("quantize", val.getString("operation").?);
            break :blk try alloc.dupe(u8, val.getString("job_id").?);
        },
        .err => return error.TestUnexpectedResult,
    };
    defer alloc.free(job_id);

    var done = try testWaitJobTerminal(alloc, io, &store, job_id);
    defer done.deinit(alloc);
    try std.testing.expectEqualStrings("succeeded", done.getString("state").?);
    const result = done.get("result").?;
    try std.testing.expectEqual(@as(i64, 1), result.getInteger("quantized_layers").?);
    try std.testing.expectEqual(@as(i64, 1), result.getInteger("non_quant_tensors").?);
    try std.testing.expectEqualStrings("u24_p4sum_k3p25", result.getString("codec").?);
    try std.testing.expect(result.getFloat("actual_quant_bpw").? > 3.0);
    try std.testing.expect(result.getFloat("sqnr_db").? > 0.0);

    const status_text = try std.fmt.allocPrint(alloc, "{{\"job_id\":\"{s}\"}}", .{job_id});
    defer alloc.free(status_text);
    var status_args = try testParse(alloc, status_text);
    defer status_args.deinit(alloc);
    var status_outcome = server.callTool(alloc, "hi2_status", &status_args);
    switch (status_outcome) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("succeeded", val.getString("state").?);
            try std.testing.expectEqual(@as(i64, 1), val.get("result").?.getInteger("quantized_layers").?);
            try std.testing.expectEqualStrings("u24_p4sum_k3p25", val.get("result").?.getString("codec").?);
        },
        .err => return error.TestUnexpectedResult,
    }

    const job_dir = try pipeline.pathJoin(alloc, jobs_root, job_id);
    defer alloc.free(job_dir);
    const receipt_path = try pipeline.pathJoin(alloc, job_dir, "receipt.json");
    defer alloc.free(receipt_path);
    var receipt = try pipeline.readJsonFile(alloc, io, receipt_path, 64 * 1024 * 1024);
    defer receipt.deinit(alloc);
    try std.testing.expectEqual(@as(i64, 1), receipt.getInteger("schema_version").?);
    try std.testing.expectEqualStrings(job_id, receipt.getString("job_id").?);
    try std.testing.expectEqual(@as(usize, 32), receipt.getString("token").?.len);
    try std.testing.expectEqualStrings("succeeded", receipt.getString("state").?);
    try std.testing.expect(receipt.get("error").?.isNull());
    try std.testing.expectEqual(@as(i64, 1), receipt.get("result").?.getInteger("quantized_layers").?);
    const worker_log = try pipeline.pathJoin(alloc, job_dir, "worker.log");
    defer alloc.free(worker_log);
    try std.testing.expect(try pipeline.pathIsFile(io, alloc, worker_log));

    const manifest_path = try pipeline.pathJoin(alloc, dst, "hi2_run.json");
    defer alloc.free(manifest_path);
    try std.testing.expect(try pipeline.pathIsFile(io, alloc, manifest_path));
    var manifest = try pipeline.readJsonFile(alloc, io, manifest_path, 64 * 1024 * 1024);
    defer manifest.deinit(alloc);
    try std.testing.expectEqualStrings("succeeded", manifest.getString("state").?);
    try std.testing.expectEqual(@as(i64, 1), manifest.get("result").?.getInteger("quantized_layers").?);

    const model_out = try pipeline.pathJoin(alloc, dst, "model.safetensors");
    defer alloc.free(model_out);
    try std.testing.expect(try pipeline.pathIsFile(io, alloc, model_out));
    const cfg_path = try pipeline.pathJoin(alloc, dst, "config.json");
    defer alloc.free(cfg_path);
    var out_cfg = try pipeline.readJsonFile(alloc, io, cfg_path, 64 * 1024 * 1024);
    defer out_cfg.deinit(alloc);
    const qcfg = out_cfg.get("quantization_config") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("hi2", qcfg.getString("quant_method").?);
    try std.testing.expectEqualStrings("6.2", qcfg.getString("format_version").?);
    try std.testing.expectEqualStrings("u24_trellis", qcfg.getString("codebook").?);
    try std.testing.expectEqualStrings("u24_p4sum_k3p25", qcfg.get("requires").?.array[0].asString().?);
    try std.testing.expectEqual(@as(i64, 128), qcfg.getInteger("blk_k").?);
    const report_path = try pipeline.pathJoin(alloc, dst, "hi2v6_report.json");
    defer alloc.free(report_path);
    var report = try pipeline.readJsonFile(alloc, io, report_path, 64 * 1024 * 1024);
    defer report.deinit(alloc);
    try std.testing.expectEqualStrings("u24_p4sum_k3p25", report.getString("codec").?);
    try std.testing.expectEqual(@as(i64, 1), report.getInteger("quantized_layers").?);

    var cp = try pipeline.Checkpoint.open(alloc, io, dst);
    defer cp.deinit();
    for ([_][]const u8{
        "model.layers.0.self_attn.q_proj.hi2v6_codes",
        "model.layers.0.self_attn.q_proj.hi2v6_tile_off",
        "model.layers.0.self_attn.q_proj.hi2v6_tile_code_id",
        "model.layers.0.self_attn.q_proj.hi2v6_row_scale",
        "model.layers.0.self_attn.q_proj.hi2v6_blk_scale",
    }) |field_name| {
        try std.testing.expect(cp.weight_map.get(field_name) != null);
    }
    try std.testing.expect(cp.weight_map.get("model.layers.0.self_attn.q_proj.weight") == null);
    try std.testing.expect(cp.weight_map.get("model.layers.0.input_layernorm.weight") != null);
}

test "hi2_quantize malformed config fails queued job instead of hanging" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const model_root = try pipeline.pathJoin(alloc, root, "models");
    defer alloc.free(model_root);
    const model_dir = try pipeline.pathJoin(alloc, model_root, "toy");
    defer alloc.free(model_dir);
    const out_root = try pipeline.pathJoin(alloc, root, "outputs");
    defer alloc.free(out_root);
    const state_root = try pipeline.pathJoin(alloc, root, "state");
    defer alloc.free(state_root);
    try testMakeToyQuantModel(alloc, io, model_dir);
    try std.Io.Dir.cwd().createDirPath(io, out_root);
    var policy = try WorkspacePolicy.init(alloc, io, &.{model_root}, &.{}, &.{out_root}, state_root);
    defer policy.deinit();
    const jobs_root = try pipeline.pathJoin(alloc, state_root, "jobs");
    defer alloc.free(jobs_root);
    var store = try JobStore.init(alloc, io, jobs_root);
    defer store.deinit();
    var server = try McpServer.init(alloc, io, &policy, &store, .{});
    const dst = try pipeline.pathJoin(alloc, out_root, "bad-queued");
    defer alloc.free(dst);

    const bad_text = try std.fmt.allocPrint(
        alloc,
        "{{\"recipe\":{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"devices\":[\"cpu\"],\"qad\":false,\"verify\":false,\"allow_nonproduction\":true,\"target_bpw\":0}}}},\"idempotency_key\":\"bad-input\"}}",
        .{ model_dir, dst },
    );
    defer alloc.free(bad_text);
    var bad_args = try testParse(alloc, bad_text);
    defer bad_args.deinit(alloc);
    const bad_outcome = server.callTool(alloc, "hi2_quantize", &bad_args);
    try std.testing.expect(bad_outcome == .err);
    try std.testing.expectEqualStrings("invalid_request", bad_outcome.err.code);
    {
        const queued = try store.queuedJobIds(alloc, null);
        defer {
            for (queued) |id| alloc.free(id);
            alloc.free(queued);
        }
        try std.testing.expectEqual(@as(usize, 0), queued.len);
    }

    const recipe_text = try std.fmt.allocPrint(
        alloc,
        "{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"devices\":[\"cpu\"],\"qad\":false,\"verify\":false,\"allow_nonproduction\":true,\"target_bpw\":3.5}}}}",
        .{ model_dir, dst },
    );
    defer alloc.free(recipe_text);
    var recipe_doc = try testParse(alloc, recipe_text);
    defer recipe_doc.deinit(alloc);
    var normalized = try validateRecipe(&policy, alloc, &recipe_doc);
    defer normalized.deinit(alloc);
    var record = try store.submit(alloc, "quantize", &normalized, "malformed-queued");
    defer record.deinit(alloc);
    const job_id = try alloc.dupe(u8, record.getString("job_id").?);
    defer alloc.free(job_id);
    try std.testing.expectEqualStrings("queued", record.getString("state").?);

    const registry_path = try pipeline.pathJoin(alloc, jobs_root, "jobs.json");
    defer alloc.free(registry_path);
    var registry = try pipeline.readJsonFile(alloc, io, registry_path, 512 * 1024 * 1024);
    defer registry.deinit(alloc);
    const jobs_ptr = registry.getPtr("jobs") orelse return error.TestUnexpectedResult;
    const row_ptr = jobs_ptr.getPtr(job_id) orelse return error.TestUnexpectedResult;
    const request_ptr = row_ptr.getPtr("request") orelse return error.TestUnexpectedResult;
    try pipeline.jsonObjectPut(alloc, &request_ptr.object, "schema_version", .{ .integer = 2 });
    try pipeline.atomicWriteJson(alloc, io, registry_path, &registry);

    var recovered_server = try McpServer.init(alloc, io, &policy, &store, .{});
    const status_text = try std.fmt.allocPrint(alloc, "{{\"job_id\":\"{s}\"}}", .{job_id});
    defer alloc.free(status_text);
    var status_args = try testParse(alloc, status_text);
    defer status_args.deinit(alloc);
    var status_outcome = recovered_server.callTool(alloc, "hi2_status", &status_args);
    switch (status_outcome) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings(job_id, val.getString("job_id").?);
        },
        .err => return error.TestUnexpectedResult,
    }

    var failed = try testWaitJobTerminal(alloc, io, &store, job_id);
    defer failed.deinit(alloc);
    try std.testing.expectEqualStrings("failed", failed.getString("state").?);
    try std.testing.expectEqualStrings("InvalidRecipeDocument", failed.get("error").?.getString("type").?);
    const job_dir = try pipeline.pathJoin(alloc, jobs_root, job_id);
    defer alloc.free(job_dir);
    const receipt_path = try pipeline.pathJoin(alloc, job_dir, "receipt.json");
    defer alloc.free(receipt_path);
    var receipt = try pipeline.readJsonFile(alloc, io, receipt_path, 64 * 1024 * 1024);
    defer receipt.deinit(alloc);
    try std.testing.expectEqualStrings("failed", receipt.getString("state").?);
    try std.testing.expectEqualStrings("InvalidRecipeDocument", receipt.get("error").?.getString("type").?);
    const worker_log = try pipeline.pathJoin(alloc, job_dir, "worker.log");
    defer alloc.free(worker_log);
    try std.testing.expect(try pipeline.pathIsFile(io, alloc, worker_log));
    {
        const queued = try store.queuedJobIds(alloc, null);
        defer {
            for (queued) |id| alloc.free(id);
            alloc.free(queued);
        }
        try std.testing.expectEqual(@as(usize, 0), queued.len);
    }
}

test "queued quantize job recovers on MCP restart" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const model_root = try pipeline.pathJoin(alloc, root, "models");
    defer alloc.free(model_root);
    const model_dir = try pipeline.pathJoin(alloc, model_root, "toy");
    defer alloc.free(model_dir);
    const out_root = try pipeline.pathJoin(alloc, root, "outputs");
    defer alloc.free(out_root);
    const state_root = try pipeline.pathJoin(alloc, root, "state");
    defer alloc.free(state_root);
    try testMakeToyQuantModel(alloc, io, model_dir);
    try std.Io.Dir.cwd().createDirPath(io, out_root);
    var policy = try WorkspacePolicy.init(alloc, io, &.{model_root}, &.{}, &.{out_root}, state_root);
    defer policy.deinit();
    const jobs_root = try pipeline.pathJoin(alloc, state_root, "jobs");
    defer alloc.free(jobs_root);
    var store = try JobStore.init(alloc, io, jobs_root);
    defer store.deinit();
    const dst = try pipeline.pathJoin(alloc, out_root, "recovered");
    defer alloc.free(dst);
    const recipe_text = try std.fmt.allocPrint(
        alloc,
        "{{\"schema_version\":1,\"config\":{{\"src\":\"{s}\",\"dst\":\"{s}\",\"devices\":[\"cpu\"],\"qad\":false,\"verify\":false,\"allow_nonproduction\":true,\"target_bpw\":3.5}}}}",
        .{ model_dir, dst },
    );
    defer alloc.free(recipe_text);
    var recipe_doc = try testParse(alloc, recipe_text);
    defer recipe_doc.deinit(alloc);
    var normalized = try validateRecipe(&policy, alloc, &recipe_doc);
    defer normalized.deinit(alloc);
    var record = try store.submit(alloc, "quantize", &normalized, "recover-key");
    defer record.deinit(alloc);
    const job_id = try alloc.dupe(u8, record.getString("job_id").?);
    defer alloc.free(job_id);
    try std.testing.expectEqualStrings("queued", record.getString("state").?);

    const job_dir = try pipeline.pathJoin(alloc, jobs_root, job_id);
    defer alloc.free(job_dir);
    const supervisor_lock = try pipeline.pathJoin(alloc, job_dir, "supervisor.lock");
    defer alloc.free(supervisor_lock);
    var contention = try pipeline.LockGuard.acquire(io, supervisor_lock);
    defer contention.release();

    var recovered_server = try McpServer.init(alloc, io, &policy, &store, .{});
    io.sleep(std.Io.Duration.fromMilliseconds(100), .awake) catch {};
    contention.release();

    var done = try testWaitJobTerminal(alloc, io, &store, job_id);
    defer done.deinit(alloc);
    try std.testing.expectEqualStrings("succeeded", done.getString("state").?);
    try std.testing.expectEqual(@as(i64, 1), done.get("result").?.getInteger("quantized_layers").?);

    const status_text = try std.fmt.allocPrint(alloc, "{{\"job_id\":\"{s}\"}}", .{job_id});
    defer alloc.free(status_text);
    var status_args = try testParse(alloc, status_text);
    defer status_args.deinit(alloc);
    var status_outcome = recovered_server.callTool(alloc, "hi2_status", &status_args);
    switch (status_outcome) {
        .ok => |*val| {
            defer val.deinit(alloc);
            try std.testing.expectEqualStrings("succeeded", val.getString("state").?);
            try std.testing.expectEqual(@as(i64, 1), val.get("result").?.getInteger("quantized_layers").?);
        },
        .err => return error.TestUnexpectedResult,
    }
    const model_out = try pipeline.pathJoin(alloc, dst, "model.safetensors");
    defer alloc.free(model_out);
    try std.testing.expect(try pipeline.pathIsFile(io, alloc, model_out));
}
