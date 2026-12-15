const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const api = @import("openai_anthropic.zig");

const writeAllFd = util.common.writeAllFd;
const tok_mod = @import("../loader/tokenizer.zig");
const backend_mod = @import("../model/backend.zig");
const mm = @import("multimodal_decode.zig");
const vcn = @import("../hal/vcn.zig");
const prof_mod = @import("../sched/prof.zig");
const telemetry = @import("../gpu/telemetry.zig");

pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 200_054;

pub const MAX_CONNS: usize = 32;
pub const RX_INIT_CAP: usize = 64 * 1024;
pub const RX_GROW_STEP: usize = 64 * 1024;
pub const MAX_HEADER_BYTES: usize = 64 * 1024;
pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB
pub const MAX_RX_BYTES: usize = MAX_HEADER_BYTES + MAX_BODY_BYTES;

pub const ServerConfig = struct {
    max_conns: usize = MAX_CONNS,
    max_header_bytes: usize = MAX_HEADER_BYTES,
    max_body_bytes: usize = MAX_BODY_BYTES,
    served_model_name: []const u8 = "inkling-2-mini",
    chat_template: api.ChatTemplate = .inkling2,
    default_eos_id: ?u32 = null,
    image_token_id: u32 = DEFAULT_IMAGE_TOKEN_ID,
    telemetry_sampler: ?*telemetry.GpuTelemetrySampler = null,

    pub fn validate(self: ServerConfig) !ServerConfig {
        if (self.max_conns == 0 or self.max_conns > 1024) return error.InvalidArgs;
        if (self.max_header_bytes < 4096 or self.max_header_bytes > 1024 * 1024) return error.InvalidArgs;
        if (self.max_body_bytes < 1024 * 1024 or self.max_body_bytes > 512 * 1024 * 1024) return error.InvalidArgs;
        return self;
    }

    pub fn maxRxBytes(self: ServerConfig) usize {
        return self.max_header_bytes + self.max_body_bytes;
    }
};

const SOCK_TAG_ACCEPT: u64 = 1;
const SOCK_TAG_TIMEOUT: u64 = 2;
const SOCK_TAG_CANCEL_IGNORE: u64 = 3;
const SOCK_TAG_WAKE: u64 = 4;

const OP_RECV: u8 = 1;
const OP_SEND: u8 = 2;
const OP_POLL: u8 = 3;

fn connTag(op: u8, gen: u32, idx: usize) u64 {
    return (@as(u64, op) << 48) | (@as(u64, gen) << 16) | @as(u64, @intCast(idx));
}

const FutexMutex = struct {
    state: std.atomic.Value(u32) = .init(0),

    fn lock(self: *FutexMutex) void {
        if (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return;
        while (true) {
            if (self.state.swap(2, .acquire) == 0) return;
            _ = linux.futex_4arg(&self.state.raw, .{ .cmd = .WAIT, .private = true }, 2, null);
        }
    }

    fn unlock(self: *FutexMutex) void {
        if (self.state.swap(0, .release) == 2) {
            _ = linux.futex_3arg(&self.state.raw, .{ .cmd = .WAKE, .private = true }, 1);
        }
    }
};

const FutexEvent = struct {
    seq: std.atomic.Value(u32) = .init(0),

    fn notify(self: *FutexEvent) void {
        _ = self.seq.fetchAdd(1, .release);
        _ = linux.futex_3arg(&self.seq.raw, .{ .cmd = .WAKE, .private = true }, 1);
    }

    fn wait(self: *FutexEvent, expected: u32) void {
        _ = linux.futex_4arg(&self.seq.raw, .{ .cmd = .WAIT, .private = true }, expected, null);
    }
};

const EngineCmd = union(enum) {
    enqueue: struct {
        conn_idx: usize,
        conn_gen: u32,
        prompt_ids: []u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_id: ?u32,
    },
    cancel: u64,
};

const EngineEvent = union(enum) {
    enqueued: struct {
        conn_idx: usize,
        conn_gen: u32,
        req_id: u64,
    },
    enqueue_err: struct {
        conn_idx: usize,
        conn_gen: u32,
        err: anyerror,
    },
    delta: backend_mod.TokenDelta,
};

const ConnState = struct {
    in_use: bool = false,
    closing: bool = false,
    gen: u32 = 1,
    fd: linux.fd_t = -1,
    rx_buf: []u8 = &.{},
    rx_len: usize = 0,
    rx_expected_total: usize = 0,
    recv_armed: bool = false,

    // Double-buffered TX: `tx_sending` stays immutable while `send_armed == true`.
    tx_sending: std.ArrayList(u8) = std.ArrayList(u8).empty,
    tx_pending: std.ArrayList(u8) = std.ArrayList(u8).empty,
    tx_off: usize = 0,
    send_armed: bool = false,
    poll_armed: bool = false,
    close_after_send: bool = false,
    keep_alive: bool = true,

    // Active generation metadata
    req_id: u64 = 0,
    enqueue_pending: bool = false,
    route: api.RouteKind = .not_found,
    stream: bool = false,
    include_usage: bool = false,
    model_name: []u8 = &.{},
    escaped_model_name: []const u8 = &.{},
    escaped_model_owned: bool = false,
    stream_text_acc: std.ArrayList(u8) = std.ArrayList(u8).empty,
    audio_acc: std.ArrayList(u8) = std.ArrayList(u8).empty,
    stream_dec: ?tok_mod.BpeTokenizer.StreamDecoder = null,
    prompt_tokens_n: usize = 0,
};

pub const HttpParseResult = struct {
    complete: bool = false,
    method: []const u8 = "",
    target: []const u8 = "",
    body: []const u8 = "",
    total_consumed: usize = 0,
    expected_total_bytes: usize = 0,
    keep_alive: bool = true,
};

pub fn parseHttpRequest(buf: []const u8) !HttpParseResult {
    return parseHttpRequestWithLimits(buf, MAX_HEADER_BYTES, MAX_BODY_BYTES);
}

pub fn parseHttpRequestWithLimits(buf: []const u8, max_header_bytes: usize, max_body_bytes: usize) !HttpParseResult {
    const hdr_end = std.mem.indexOf(u8, buf, "\r\n\r\n") orelse {
        if (buf.len > max_header_bytes) return error.HeadersTooLarge;
        return .{ .complete = false };
    };
    if (hdr_end > max_header_bytes) return error.HeadersTooLarge;

    const hdr = buf[0..hdr_end];
    const first_eol = std.mem.indexOf(u8, hdr, "\r\n") orelse hdr.len;
    const req_line = hdr[0..first_eol];

    const sp1 = std.mem.indexOfScalar(u8, req_line, ' ') orelse return error.MalformedHttp;
    const method = req_line[0..sp1];
    const rest = req_line[sp1 + 1 ..];
    const sp2 = std.mem.indexOfScalar(u8, rest, ' ') orelse return error.MalformedHttp;
    const target = rest[0..sp2];
    if (method.len == 0 or target.len == 0) return error.MalformedHttp;

    var content_len: usize = 0;
    var keep_alive = true;
    var it = std.mem.splitSequence(u8, hdr[first_eol..], "\r\n");
    while (it.next()) |line| {
        if (line.len == 0) continue;
        if (std.ascii.startsWithIgnoreCase(line, "content-length:")) {
            const val = std.mem.trim(u8, line["content-length:".len..], " \t");
            const parsed_cl = std.fmt.parseInt(usize, val, 10) catch return error.MalformedHttp;
            if (parsed_cl > max_body_bytes) return error.PayloadTooLarge;
            content_len = parsed_cl;
        } else if (std.ascii.startsWithIgnoreCase(line, "connection:")) {
            const val = std.mem.trim(u8, line["connection:".len..], " \t");
            if (std.ascii.eqlIgnoreCase(val, "close")) keep_alive = false;
        }
    }

    const body_start = hdr_end + 4;
    const expected_total = body_start + content_len;
    if (buf.len < expected_total) {
        return .{
            .complete = false,
            .expected_total_bytes = expected_total,
        };
    }

    return .{
        .complete = true,
        .method = method,
        .target = target,
        .body = buf[body_start..][0..content_len],
        .total_consumed = expected_total,
        .expected_total_bytes = expected_total,
        .keep_alive = keep_alive,
    };
}

fn formatHttpResponse(
    allocator: std.mem.Allocator,
    status_line: []const u8,
    content_type: []const u8,
    body: []const u8,
    keep_alive: bool,
) ![]u8 {
    return try std.fmt.allocPrint(
        allocator,
        "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: {s}\r\n\r\n{s}",
        .{ status_line, content_type, body.len, if (keep_alive) "keep-alive" else "close", body },
    );
}

fn formatHttpJsonResponse(allocator: std.mem.Allocator, status_line: []const u8, body: []const u8, keep_alive: bool) ![]u8 {
    return formatHttpResponse(allocator, status_line, "application/json", body, keep_alive);
}

const HTTP_SSE_HEADER =
    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";

fn appendHttpChunk(allocator: std.mem.Allocator, dst: *std.ArrayList(u8), payload: []const u8) !void {
    if (payload.len == 0) return;
    var len_buf: [32]u8 = undefined;
    const hex = try std.fmt.bufPrint(&len_buf, "{x}\r\n", .{payload.len});
    try dst.appendSlice(allocator, hex);
    try dst.appendSlice(allocator, payload);
    try dst.appendSlice(allocator, "\r\n");
}

fn appendHttpChunkWith(
    allocator: std.mem.Allocator,
    dst: *std.ArrayList(u8),
    ctx: anytype,
    comptime appendFn: anytype,
) !void {
    const start = dst.items.len;
    errdefer dst.shrinkRetainingCapacity(start);
    try appendFn(ctx, allocator, dst);
    const payload_len = dst.items.len - start;
    if (payload_len == 0) return;
    var len_buf: [32]u8 = undefined;
    const hex = try std.fmt.bufPrint(&len_buf, "{x}\r\n", .{payload_len});
    try dst.resize(allocator, start + hex.len + payload_len + 2);
    std.mem.copyBackwards(
        u8,
        dst.items[start + hex.len .. start + hex.len + payload_len],
        dst.items[start .. start + payload_len],
    );
    @memcpy(dst.items[start .. start + hex.len], hex);
    @memcpy(dst.items[start + hex.len + payload_len .. start + hex.len + payload_len + 2], "\r\n");
}

pub const IoUringHttpServer = struct {
    allocator: std.mem.Allocator,
    listen_fd: linux.fd_t,
    bound_port: u16,
    ring: linux.IoUring,
    conns: []ConnState,
    max_header_bytes: usize = MAX_HEADER_BYTES,
    max_body_bytes: usize = MAX_BODY_BYTES,
    served_model_name: []const u8 = "inkling-2-mini",
    escaped_served_model_name: []u8,
    chat_template: api.ChatTemplate = .inkling2,
    default_eos_id: ?u32 = null,
    image_token_id: u32 = DEFAULT_IMAGE_TOKEN_ID,
    engine: backend_mod.EngineBackend,
    model_info: backend_mod.ModelInfo,
    tok: ?*const tok_mod.BpeTokenizer,
    wake_fd: linux.fd_t,
    wake_buf: u64 = 0,
    wake_armed: bool = false,
    io_mu: FutexMutex = .{},
    worker_event: FutexEvent = .{},
    worker_stop: std.atomic.Value(bool) = .init(false),
    worker_active: bool = false,
    worker_err: ?anyerror = null,
    inbox: std.ArrayList(EngineCmd) = std.ArrayList(EngineCmd).empty,
    outbox: std.ArrayList(EngineEvent) = std.ArrayList(EngineEvent).empty,
    req_to_conn: std.AutoHashMapUnmanaged(u64, usize) = .empty,
    dirty_flags: []bool,
    dirty_conns: std.ArrayList(usize) = std.ArrayList(usize).empty,
    metrics_cache: api.EngineMetricsSnapshot = .{},
    accept_armed: bool = false,
    timeout_armed: bool = false,
    next_gen: u32 = 1,
    http_err_400: u64 = 0,
    http_err_413: u64 = 0,
    http_err_422: u64 = 0,
    http_err_500: u64 = 0,
    prof: ?*prof_mod.ProfSession = null,
    telemetry_sampler: ?*telemetry.GpuTelemetrySampler = null,

    pub fn init(
        allocator: std.mem.Allocator,
        bind_ip: [4]u8,
        port: u16,
        engine: backend_mod.EngineBackend,
        tok: ?*const tok_mod.BpeTokenizer,
    ) !IoUringHttpServer {
        return initWithConfig(allocator, bind_ip, port, engine, tok, .{});
    }

    pub fn initWithConfig(
        allocator: std.mem.Allocator,
        bind_ip: [4]u8,
        port: u16,
        engine: backend_mod.EngineBackend,
        tok: ?*const tok_mod.BpeTokenizer,
        srv_cfg_in: ServerConfig,
    ) !IoUringHttpServer {
        const sc = try srv_cfg_in.validate();
        const conns = try allocator.alloc(ConnState, sc.max_conns);
        errdefer allocator.free(conns);
        @memset(conns, ConnState{});
        const dirty_flags = try allocator.alloc(bool, sc.max_conns);
        errdefer allocator.free(dirty_flags);
        @memset(dirty_flags, false);
        const escaped_served_model_name = try api.jsonEscapedAlloc(allocator, sc.served_model_name);
        errdefer allocator.free(escaped_served_model_name);

        const sa_pipe = linux.Sigaction{
            .handler = .{ .handler = linux.SIG.IGN },
            .mask = linux.sigemptyset(),
            .flags = 0,
        };
        _ = linux.sigaction(.PIPE, &sa_pipe, null);

        const s_rc = linux.socket(linux.AF.INET, linux.SOCK.STREAM | linux.SOCK.NONBLOCK | linux.SOCK.CLOEXEC, linux.IPPROTO.TCP);
        if (linux.errno(s_rc) != .SUCCESS) return error.SocketFailed;
        const lfd: linux.fd_t = @intCast(s_rc);
        errdefer _ = linux.close(lfd);

        const e_rc = linux.eventfd(0, linux.EFD.NONBLOCK | linux.EFD.CLOEXEC);
        if (linux.errno(e_rc) != .SUCCESS) return error.EventFdFailed;
        const wfd: linux.fd_t = @intCast(e_rc);
        errdefer _ = linux.close(wfd);

        const one: u32 = 1;
        _ = linux.setsockopt(lfd, linux.SOL.SOCKET, linux.SO.REUSEADDR, std.mem.asBytes(&one), @sizeOf(u32));

        var sa = linux.sockaddr.in{
            .family = linux.AF.INET,
            .port = std.mem.nativeToBig(u16, port),
            .addr = @bitCast(bind_ip),
        };
        const b_rc = linux.bind(lfd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in));
        if (linux.errno(b_rc) != .SUCCESS) return error.BindFailed;

        const backlog: u32 = @intCast(@max(@as(usize, 64), sc.max_conns * 2));
        const l_rc = linux.listen(lfd, backlog);
        if (linux.errno(l_rc) != .SUCCESS) return error.ListenFailed;

        var bound_sa = std.mem.zeroes(linux.sockaddr.in);
        var slen: linux.socklen_t = @sizeOf(linux.sockaddr.in);
        const g_rc = linux.getsockname(lfd, @ptrCast(&bound_sa), &slen);
        if (linux.errno(g_rc) != .SUCCESS) return error.GetsocknameFailed;
        const actual_port = std.mem.bigToNative(u16, bound_sa.port);

        const raw_entries = @min(@as(usize, 4096), @max(@as(usize, 256), sc.max_conns * 4));
        const ring_entries: u16 = @intCast(try std.math.ceilPowerOfTwo(usize, raw_entries));
        const ring = try linux.IoUring.init(ring_entries, 0);

        return .{
            .allocator = allocator,
            .listen_fd = lfd,
            .bound_port = actual_port,
            .ring = ring,
            .conns = conns,
            .max_header_bytes = sc.max_header_bytes,
            .max_body_bytes = sc.max_body_bytes,
            .served_model_name = sc.served_model_name,
            .escaped_served_model_name = escaped_served_model_name,
            .chat_template = sc.chat_template,
            .default_eos_id = sc.default_eos_id,
            .image_token_id = sc.image_token_id,
            .engine = engine,
            .model_info = engine.modelInfo(),
            .tok = tok,
            .wake_fd = wfd,
            .dirty_flags = dirty_flags,
            .metrics_cache = engine.snapshotMetrics(),
            .prof = if (engine.profSessionOpaque()) |op| @ptrCast(@alignCast(op)) else null,
            .telemetry_sampler = sc.telemetry_sampler,
        };
    }

    pub fn deinit(self: *IoUringHttpServer) void {
        if (self.wake_armed) {
            _ = self.ring.cancel(SOCK_TAG_CANCEL_IGNORE, SOCK_TAG_WAKE, 0) catch {};
            self.wake_armed = false;
        }
        for (self.inbox.items) |*cmd| {
            switch (cmd.*) {
                .enqueue => |*ec| {
                    self.allocator.free(ec.prompt_ids);
                    for (ec.images) |*im| im.deinit();
                    if (ec.images.len > 0) self.allocator.free(ec.images);
                },
                .cancel => {},
            }
        }
        self.inbox.deinit(self.allocator);
        for (self.outbox.items) |ev| switch (ev) {
            .delta => |d| if (d.audio) |a| self.allocator.free(a),
            else => {},
        };
        self.outbox.deinit(self.allocator);

        for (0..self.conns.len) |ci| {
            self.beginCloseConn(ci);
        }
        _ = self.ring.submit() catch {};
        var drain_cqes: [64]linux.io_uring_cqe = undefined;
        var tries: usize = 0;
        while (tries < 4) : (tries += 1) {
            var any_busy = false;
            for (self.conns) |c| {
                if (c.in_use) {
                    any_busy = true;
                    break;
                }
            }
            if (!any_busy) break;
            const n = self.ring.copy_cqes(&drain_cqes, 0) catch break;
            if (n == 0) {
                const req = linux.timespec{ .sec = 0, .nsec = 1_000_000 };
                _ = linux.nanosleep(&req, null);
                continue;
            }
            for (drain_cqes[0..n]) |cqe| {
                self.handleClosingCqe(cqe.user_data);
            }
        }
        for (0..self.conns.len) |ci| {
            self.forceFreeConn(ci);
        }
        self.dirty_conns.deinit(self.allocator);
        self.allocator.free(self.dirty_flags);
        self.req_to_conn.deinit(self.allocator);
        self.allocator.free(self.escaped_served_model_name);
        self.allocator.free(self.conns);
        self.ring.deinit();
        _ = linux.close(self.wake_fd);
        _ = linux.close(self.listen_fd);
    }

    fn armWake(self: *IoUringHttpServer) !void {
        if (self.wake_armed) return;
        _ = try self.ring.read(SOCK_TAG_WAKE, self.wake_fd, .{ .buffer = std.mem.asBytes(&self.wake_buf) }, 0);
        self.wake_armed = true;
    }

    fn notifyHttpLoop(self: *IoUringHttpServer) void {
        var one: u64 = 1;
        _ = linux.write(self.wake_fd, std.mem.asBytes(&one).ptr, 8);
    }

    fn postCancel(self: *IoUringHttpServer, req_id: u64) void {
        if (req_id == 0) return;
        if (self.worker_active) {
            self.io_mu.lock();
            self.inbox.append(self.allocator, .{ .cancel = req_id }) catch {};
            self.io_mu.unlock();
            self.worker_event.notify();
        } else {
            _ = self.engine.cancelRequest(req_id);
        }
    }

    fn clearConnReq(self: *IoUringHttpServer, c: *ConnState) void {
        if (c.req_id != 0) {
            _ = self.req_to_conn.remove(c.req_id);
            c.req_id = 0;
        }
    }

    fn cancelAndClearConnReq(self: *IoUringHttpServer, c: *ConnState) void {
        if (c.req_id != 0) {
            self.postCancel(c.req_id);
            self.clearConnReq(c);
        }
    }

    fn markDirty(self: *IoUringHttpServer, idx: usize) !void {
        if (!self.dirty_flags[idx]) {
            self.dirty_flags[idx] = true;
            try self.dirty_conns.append(self.allocator, idx);
        }
    }

    fn flushDirtySends(self: *IoUringHttpServer) void {
        const t0 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
        var bytes_queued: usize = 0;
        for (self.dirty_conns.items) |ci| {
            self.dirty_flags[ci] = false;
            const c = &self.conns[ci];
            if (!c.in_use or c.closing) continue;
            if (self.prof != null) bytes_queued += c.tx_pending.items.len;
            self.armSend(ci) catch {
                self.beginCloseConn(ci);
                continue;
            };
            if (!c.stream and c.in_use and !c.closing and !c.close_after_send and c.req_id == 0) {
                self.armRecv(ci) catch self.beginCloseConn(ci);
            }
        }
        self.dirty_conns.clearRetainingCapacity();
        if (self.prof) |p| {
            if (bytes_queued > 0) p.onIoUringFlush(bytes_queued, prof_mod.nowMonotonicNs() -| t0);
        }
    }

    fn forceFreeConn(self: *IoUringHttpServer, idx: usize) void {
        var c = &self.conns[idx];
        if (!c.in_use) return;
        self.cancelAndClearConnReq(c);
        c.enqueue_pending = false;
        if (c.fd >= 0) _ = linux.close(c.fd);
        if (c.rx_buf.len > 0) self.allocator.free(c.rx_buf);
        c.tx_sending.deinit(self.allocator);
        c.tx_pending.deinit(self.allocator);
        if (c.escaped_model_owned and c.escaped_model_name.len > 0) self.allocator.free(c.escaped_model_name);
        if (c.model_name.len > 0) self.allocator.free(c.model_name);
        c.stream_text_acc.deinit(self.allocator);
        c.audio_acc.deinit(self.allocator);
        c.* = .{};
    }

    fn tryFinalizeClose(self: *IoUringHttpServer, idx: usize) void {
        const c = &self.conns[idx];
        if (!c.in_use or !c.closing) return;
        if (c.recv_armed or c.send_armed or c.poll_armed) return;
        self.forceFreeConn(idx);
    }

    fn beginCloseConn(self: *IoUringHttpServer, idx: usize) void {
        var c = &self.conns[idx];
        if (!c.in_use) return;
        self.cancelAndClearConnReq(c);
        c.enqueue_pending = false;
        if (!c.closing) {
            c.closing = true;
            if (c.fd >= 0) {
                _ = linux.shutdown(c.fd, linux.SHUT.RDWR);
            }
            if (c.recv_armed) {
                _ = self.ring.cancel(SOCK_TAG_CANCEL_IGNORE, connTag(OP_RECV, c.gen, idx), 0) catch {};
            }
            if (c.send_armed) {
                _ = self.ring.cancel(SOCK_TAG_CANCEL_IGNORE, connTag(OP_SEND, c.gen, idx), 0) catch {};
            }
            if (c.poll_armed) {
                _ = self.ring.cancel(SOCK_TAG_CANCEL_IGNORE, connTag(OP_POLL, c.gen, idx), 0) catch {};
            }
        }
        self.tryFinalizeClose(idx);
    }

    fn handleClosingCqe(self: *IoUringHttpServer, tag: u64) void {
        if (tag < (@as(u64, 1) << 48)) return;
        const op: u8 = @intCast((tag >> 48) & 0xFF);
        const gen: u32 = @intCast((tag >> 16) & 0xFFFF_FFFF);
        const idx: usize = @intCast(tag & 0xFFFF);
        if (idx >= self.conns.len) return;
        var c = &self.conns[idx];
        if (!c.in_use or c.gen != gen) return;
        switch (op) {
            OP_RECV => c.recv_armed = false,
            OP_SEND => c.send_armed = false,
            OP_POLL => c.poll_armed = false,
            else => {},
        }
        self.tryFinalizeClose(idx);
    }

    fn ensureRxCapacity(self: *IoUringHttpServer, c: *ConnState) !void {
        std.debug.assert(!c.recv_armed);
        const max_rx = self.max_header_bytes + self.max_body_bytes;
        const desired = @max(c.rx_expected_total, c.rx_len + RX_GROW_STEP);
        if (desired <= c.rx_buf.len) return;
        if (c.rx_len >= max_rx) return error.PayloadTooLarge;
        const capped_desired = @min(desired, max_rx);
        var new_cap = @max(c.rx_buf.len, RX_INIT_CAP);
        while (new_cap < capped_desired) {
            const doubled = new_cap * 2;
            new_cap = if (doubled > max_rx) max_rx else doubled;
        }
        if (new_cap > c.rx_buf.len) {
            c.rx_buf = try self.allocator.realloc(c.rx_buf, new_cap);
        }
    }

    fn armAccept(self: *IoUringHttpServer) !void {
        if (self.accept_armed) return;
        _ = try self.ring.accept(SOCK_TAG_ACCEPT, self.listen_fd, null, null, linux.SOCK.NONBLOCK | linux.SOCK.CLOEXEC);
        self.accept_armed = true;
    }

    fn armRecv(self: *IoUringHttpServer, idx: usize) !void {
        var c = &self.conns[idx];
        if (!c.in_use or c.closing or c.recv_armed) return;
        try self.ensureRxCapacity(c);
        if (c.rx_len >= c.rx_buf.len) return error.PayloadTooLarge;
        _ = try self.ring.recv(connTag(OP_RECV, c.gen, idx), c.fd, .{ .buffer = c.rx_buf[c.rx_len..] }, 0);
        c.recv_armed = true;
    }

    fn armSend(self: *IoUringHttpServer, idx: usize) !void {
        var c = &self.conns[idx];
        if (!c.in_use or c.closing or c.send_armed) return;
        if (c.tx_off >= c.tx_sending.items.len) {
            c.tx_sending.clearRetainingCapacity();
            c.tx_off = 0;
            if (c.tx_pending.items.len == 0) {
                if (c.close_after_send) {
                    self.beginCloseConn(idx);
                }
                return;
            }
            std.mem.swap(std.ArrayList(u8), &c.tx_sending, &c.tx_pending);
        }
        _ = try self.ring.send(connTag(OP_SEND, c.gen, idx), c.fd, c.tx_sending.items[c.tx_off..], linux.MSG.NOSIGNAL);
        c.send_armed = true;
    }

    fn armDisconnectPoll(self: *IoUringHttpServer, idx: usize) !void {
        var c = &self.conns[idx];
        if (!c.in_use or c.closing or c.poll_armed) return;
        const poll_mask: u32 = linux.EPOLL.RDHUP | linux.POLL.HUP | linux.POLL.ERR;
        _ = try self.ring.poll_add(connTag(OP_POLL, c.gen, idx), c.fd, poll_mask);
        c.poll_armed = true;
    }

    fn cancelDisconnectPoll(self: *IoUringHttpServer, idx: usize) void {
        const c = &self.conns[idx];
        if (!c.in_use or !c.poll_armed) return;
        _ = self.ring.cancel(SOCK_TAG_CANCEL_IGNORE, connTag(OP_POLL, c.gen, idx), 0) catch {};
    }

    fn activeConnectionsCount(self: *const IoUringHttpServer) usize {
        var n: usize = 0;
        for (self.conns) |c| {
            if (c.in_use and !c.closing) n += 1;
        }
        return n;
    }

    fn sendErrorResponse(
        self: *IoUringHttpServer,
        idx: usize,
        status_line: []const u8,
        err_type: []const u8,
        message: []const u8,
    ) void {
        var c = &self.conns[idx];
        if (!c.in_use or c.closing) return;
        self.cancelAndClearConnReq(c);
        cancel_err: {
            const body = api.formatApiErrorJson(self.allocator, err_type, message) catch break :cancel_err;
            defer self.allocator.free(body);
            const resp = formatHttpJsonResponse(self.allocator, status_line, body, false) catch break :cancel_err;
            defer self.allocator.free(resp);
            c.tx_pending.appendSlice(self.allocator, resp) catch break :cancel_err;
            c.close_after_send = true;
            self.armSend(idx) catch {
                self.beginCloseConn(idx);
            };
            return;
        }
        self.beginCloseConn(idx);
    }

    fn handleApiError(self: *IoUringHttpServer, idx: usize, err: anyerror) void {
        switch (err) {
            error.InvalidJsonBody, error.InvalidPrompt, error.InvalidPromptLength, error.InvalidArgs => {
                self.http_err_400 += 1;
                self.sendErrorResponse(idx, "400 Bad Request", "invalid_request_error", "invalid request JSON or prompt");
            },
            error.UnsupportedMediaType,
            error.InvalidDataUri,
            error.UnsupportedImageFormat,
            error.UnsupportedPpm,
            error.TruncatedImage,
            error.InvalidPpmHeader,
            error.InvalidBmp,
            error.UnsupportedBmp,
            error.InvalidPng,
            error.UnsupportedPng,
            error.InvalidJpeg,
            error.UnsupportedJpeg,
            error.InvalidImageDimensions,
            error.InvalidMediaPayload,
            error.UnsupportedAudio,
            error.AudioTooLong,
            error.VisionNotAvailable,
            error.ImageCountMismatch,
            error.ImageTokenCountMismatch,
            error.TooManyImageTokens,
            error.InvalidImageAspect,
            error.ImageTooLarge,
            error.VisionNotSupportedYet,
            error.VisionBudgetExceeded,
            => {
                self.http_err_422 += 1;
                self.sendErrorResponse(idx, "422 Unprocessable Entity", "invalid_media_error", @errorName(err));
            },
            else => {
                self.http_err_500 += 1;
                self.sendErrorResponse(idx, "500 Internal Server Error", "internal_error", @errorName(err));
            },
        }
    }

    fn encodePromptTokens(self: *IoUringHttpServer, prompt: []const u8, images: []const mm.DecodedImage) ![]u32 {
        const minfo = self.model_info;
        const is_real = minfo.is_real_weights;
        const vocab_mod: u32 = if (minfo.vocab_size > 16) minfo.vocab_size - 8 else minfo.vocab_size;
        if (self.tok) |t| {
            if (is_real and images.len > 0) {
                const markers = [3][]const u8{ "<|content_image|>", "<|content_audio|>", "<|content_audio_seg|>" };
                var ids = std.ArrayList(u32).empty;
                errdefer ids.deinit(self.allocator);
                var cursor: usize = 0;
                var img_idx: usize = 0;
                while (cursor < prompt.len) {
                    var next_pos: usize = prompt.len;
                    var which: usize = 0;
                    for (markers, 0..) |m, mi| {
                        if (std.mem.indexOfPos(u8, prompt, cursor, m)) |p| {
                            if (p < next_pos) {
                                next_pos = p;
                                which = mi;
                            }
                        }
                    }
                    if (next_pos > cursor) {
                        const seg_ids = try t.encode(self.allocator, prompt[cursor..next_pos], false);
                        defer self.allocator.free(seg_ids);
                        try ids.appendSlice(self.allocator, seg_ids);
                    }
                    if (next_pos < prompt.len) {
                        if (img_idx >= images.len) return error.InvalidMediaPayload;
                        const item = &images[img_idx];
                        img_idx += 1;
                        const is_audio = which >= 1;
                        const is_seg = which == 2;
                        if (is_seg != item.is_seg or (!is_seg and is_audio != (item.audio_f32 != null))) return error.InvalidMediaPayload;
                        var n_cells: usize = undefined;
                        var tok_id: u32 = self.image_token_id;
                        if (is_audio) {
                            const f = minfo.audio_token_count orelse return error.UnsupportedMediaType;
                            n_cells = if (is_seg) item.audio_tokens else f(item.audio_f32.?.len);
                            tok_id = minfo.audio_token_id;
                        } else {
                            n_cells = if (minfo.image_token_count) |f| f(item.width, item.height) else item.cellCount();
                        }
                        // soundtrack segments are bare tokens between the frame groups; images and standalone audio are wrapped
                        if (!is_seg and minfo.vision_start_id != 0) try ids.append(self.allocator, minfo.vision_start_id);
                        for (0..n_cells) |_| try ids.append(self.allocator, tok_id);
                        if (!is_seg and minfo.vision_end_id != 0) try ids.append(self.allocator, minfo.vision_end_id);
                        cursor = next_pos + markers[which].len;
                    } else {
                        break;
                    }
                }
                if (ids.items.len > 0) return try ids.toOwnedSlice(self.allocator);
                ids.deinit(self.allocator);
            }
            const raw_ids = try t.encode(self.allocator, prompt, false);
            if (raw_ids.len > 0) {
                if (!is_real) {
                    for (raw_ids) |*id| id.* = (id.* % vocab_mod) + 4;
                }
                return raw_ids;
            }
            self.allocator.free(raw_ids);
        }
        const n = @max(prompt.len, 4);
        const ids = try self.allocator.alloc(u32, n);
        for (0..n) |i| {
            const b: u32 = if (i < prompt.len) prompt[i] else @intCast(i);
            ids[i] = (b % vocab_mod) + 4;
        }
        return ids;
    }

    fn decodeTokenPiece(self: *IoUringHttpServer, c: *ConnState, token_id: u32) ![]u8 {
        if (c.stream_dec) |*sd| {
            return try sd.pushToken(token_id);
        }
        const ch: u8 = @intCast('a' + (token_id % 26));
        return try std.fmt.allocPrint(self.allocator, "{c}", .{ch});
    }

    fn handleCompleteRequest(self: *IoUringHttpServer, idx: usize, parsed: HttpParseResult) !void {
        var c = &self.conns[idx];
        var req = try api.parseApiRequestWithOpts(
            self.allocator,
            parsed.method,
            parsed.target,
            parsed.body,
            self.served_model_name,
            .{
                .template = self.chat_template,
                .allow_vcn_defer = self.model_info.has_vcn,
                .supports_vision = self.model_info.supports_vision,
            },
        );
        errdefer req.deinit();

        switch (req.route) {
            .health => {
                const body = try api.formatHealthJson(self.allocator);
                defer self.allocator.free(body);
                const resp = try formatHttpJsonResponse(self.allocator, "200 OK", body, parsed.keep_alive);
                defer self.allocator.free(resp);
                try c.tx_pending.appendSlice(self.allocator, resp);
                c.close_after_send = !parsed.keep_alive;
                req.deinit();
                try self.armSend(idx);
            },
            .models => {
                const body = try api.formatModelsJson(self.allocator, self.served_model_name, self.model_info.max_seq_len);
                defer self.allocator.free(body);
                const resp = try formatHttpJsonResponse(self.allocator, "200 OK", body, parsed.keep_alive);
                defer self.allocator.free(resp);
                try c.tx_pending.appendSlice(self.allocator, resp);
                c.close_after_send = !parsed.keep_alive;
                req.deinit();
                try self.armSend(idx);
            },
            .metrics => {
                const eng_snap = if (self.worker_active) blk: {
                    self.io_mu.lock();
                    const s = self.metrics_cache;
                    self.io_mu.unlock();
                    break :blk s;
                } else self.engine.snapshotMetrics();
                const gpu_snap: ?telemetry.TelemetrySnapshot = if (self.telemetry_sampler) |sampler| blk_tel: {
                    sampler.notifyScrape();
                    break :blk_tel sampler.snapshot();
                } else null;
                const snap = api.ServerMetricsSnapshot{
                    .engine = eng_snap,
                    .active_connections = self.activeConnectionsCount(),
                    .http_err_400 = self.http_err_400,
                    .http_err_413 = self.http_err_413,
                    .http_err_422 = self.http_err_422,
                    .http_err_500 = self.http_err_500,
                    .gpu_telemetry = gpu_snap,
                };
                const body = try api.formatPrometheusMetrics(self.allocator, snap);
                defer self.allocator.free(body);
                const resp = try formatHttpResponse(
                    self.allocator,
                    "200 OK",
                    "text/plain; version=0.0.4; charset=utf-8",
                    body,
                    parsed.keep_alive,
                );
                defer self.allocator.free(resp);
                try c.tx_pending.appendSlice(self.allocator, resp);
                c.close_after_send = !parsed.keep_alive;
                req.deinit();
                try self.armSend(idx);
            },
            .debug_profile => {
                req.deinit();
                if (try self.engine.formatProfileJson(self.allocator)) |prof_json| {
                    defer self.allocator.free(prof_json);
                    const resp = try formatHttpJsonResponse(self.allocator, "200 OK", prof_json, parsed.keep_alive);
                    defer self.allocator.free(resp);
                    try c.tx_pending.appendSlice(self.allocator, resp);
                    c.close_after_send = !parsed.keep_alive;
                } else {
                    const body = try api.formatApiErrorJson(self.allocator, "profiling_disabled", "profiling disabled; start with --profile <step|phase|full> or " ++ util.env.Names.prof ++ "=step|phase|full");
                    defer self.allocator.free(body);
                    const resp = try formatHttpJsonResponse(self.allocator, "404 Not Found", body, false);
                    defer self.allocator.free(resp);
                    try c.tx_pending.appendSlice(self.allocator, resp);
                    c.close_after_send = true;
                }
                try self.armSend(idx);
            },
            .not_found => {
                const body = try api.formatApiErrorJson(self.allocator, "not_found_error", "unknown endpoint");
                defer self.allocator.free(body);
                const resp = try formatHttpJsonResponse(self.allocator, "404 Not Found", body, false);
                defer self.allocator.free(resp);
                try c.tx_pending.appendSlice(self.allocator, resp);
                c.close_after_send = true;
                req.deinit();
                try self.armSend(idx);
            },
            .completions, .chat_completions, .anthropic_messages => {
                const prompt_ids = try self.encodePromptTokens(req.prompt_text, req.images);
                errdefer self.allocator.free(prompt_ids);
                const eos_id = (if (self.tok) |t| t.eos_id else null) orelse self.default_eos_id;

                c.route = req.route;
                c.stream = req.sampling.stream;
                c.include_usage = req.include_usage;
                c.keep_alive = parsed.keep_alive;
                if (c.escaped_model_owned and c.escaped_model_name.len > 0) self.allocator.free(c.escaped_model_name);
                c.escaped_model_name = &.{};
                c.escaped_model_owned = false;
                if (c.model_name.len > 0) self.allocator.free(c.model_name);
                c.model_name = req.model_name;
                req.model_name = &.{};
                if (std.mem.eql(u8, c.model_name, self.served_model_name)) {
                    c.escaped_model_name = self.escaped_served_model_name;
                } else {
                    c.escaped_model_name = try api.jsonEscapedAlloc(self.allocator, c.model_name);
                    c.escaped_model_owned = true;
                }
                c.prompt_tokens_n = prompt_ids.len;
                c.stream_text_acc.clearRetainingCapacity();
                c.audio_acc.clearRetainingCapacity();
                c.stream_dec = if (self.tok) |t| tok_mod.BpeTokenizer.StreamDecoder.init(t, self.allocator, true) else null;

                const imgs = req.images;
                req.images = &.{};
                self.allocator.free(req.prompt_text);
                req.prompt_text = &.{};

                if (self.worker_active) {
                    c.enqueue_pending = true;
                    self.io_mu.lock();
                    self.inbox.append(self.allocator, .{ .enqueue = .{
                        .conn_idx = idx,
                        .conn_gen = c.gen,
                        .prompt_ids = prompt_ids,
                        .images = imgs,
                        .sampling = req.sampling,
                        .eos_id = eos_id,
                    } }) catch |err| {
                        self.io_mu.unlock();
                        c.enqueue_pending = false;
                        for (imgs) |*im| @constCast(im).deinit();
                        if (imgs.len > 0) self.allocator.free(imgs);
                        return err;
                    };
                    self.io_mu.unlock();
                    self.worker_event.notify();
                } else {
                    defer self.allocator.free(prompt_ids);
                    const rid = self.engine.enqueue(prompt_ids, imgs, req.sampling, eos_id) catch |err| {
                        for (imgs) |*im| im.deinit();
                        self.allocator.free(imgs);
                        return err;
                    };
                    try self.onRequestEnqueued(idx, rid, false);
                }
            },
        }
    }

    fn appendOpenAiChunkedDelta(
        self: *IoUringHttpServer,
        c: *ConnState,
        delta_text: []const u8,
        finish_reason: ?[]const u8,
    ) !void {
        try appendHttpChunkWith(
            self.allocator,
            &c.tx_pending,
            .{ c.route == .chat_completions, c.req_id, c.escaped_model_name, delta_text, finish_reason },
            struct {
                fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                    try api.appendOpenAiSseDeltaEscaped(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3], ctx[4]);
                }
            }.run,
        );
    }

    fn onRequestEnqueued(self: *IoUringHttpServer, idx: usize, rid: u64, coalesce_send: bool) !void {
        var c = &self.conns[idx];
        c.enqueue_pending = false;
        c.req_id = rid;
        try self.req_to_conn.put(self.allocator, rid, idx);
        try self.armDisconnectPoll(idx);

        if (c.stream) {
            try c.tx_pending.appendSlice(self.allocator, HTTP_SSE_HEADER);
            if (c.route == .anthropic_messages) {
                try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ rid, c.escaped_model_name, c.prompt_tokens_n }, struct {
                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                        try api.appendAnthropicSseStartEscaped(alloc, out, ctx[0], ctx[1], ctx[2]);
                    }
                }.run);
            }
            if (coalesce_send) {
                try self.markDirty(idx);
            } else {
                try self.armSend(idx);
            }
        }
    }

    fn processSingleDelta(self: *IoUringHttpServer, d: backend_mod.TokenDelta) !void {
        defer if (d.audio) |a| self.allocator.free(a);
        const ci = self.req_to_conn.get(d.req_id) orelse return;
        var c = &self.conns[ci];
        if (!c.in_use or c.closing or c.req_id != d.req_id) return;
        const piece = if (d.emit_text) try self.decodeTokenPiece(c, d.token_id) else try self.allocator.alloc(u8, 0);
        defer self.allocator.free(piece);
        if (d.audio) |pcm| {
            const bytes = std.mem.sliceAsBytes(pcm);
            if (c.stream and c.route == .chat_completions) {
                try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ c.req_id, c.escaped_model_name, bytes }, struct {
                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                        try api.appendOpenAiSseAudioEscaped(alloc, out, ctx[0], ctx[1], ctx[2]);
                    }
                }.run);
            } else {
                try c.audio_acc.appendSlice(self.allocator, bytes);
            }
        }

        if (c.stream) {
            switch (c.route) {
                .completions, .chat_completions => {
                    if (piece.len > 0) {
                        try self.appendOpenAiChunkedDelta(c, piece, null);
                    }
                    if (d.finished) {
                        if (c.stream_dec) |*sd| {
                            const rem = try sd.flush();
                            defer self.allocator.free(rem);
                            if (rem.len > 0) {
                                try self.appendOpenAiChunkedDelta(c, rem, null);
                            }
                        }
                        try self.appendOpenAiChunkedDelta(c, "", d.finish_reason);
                        if (c.include_usage) {
                            try appendHttpChunkWith(
                                self.allocator,
                                &c.tx_pending,
                                .{ c.route == .chat_completions, c.req_id, c.escaped_model_name, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens },
                                struct {
                                    fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                                        try api.appendOpenAiSseUsageEscaped(alloc, out, ctx[0], ctx[1], ctx[2], ctx[3], ctx[4], ctx[5]);
                                    }
                                }.run,
                            );
                        }
                        try appendHttpChunk(self.allocator, &c.tx_pending, "data: [DONE]\n\n");
                        try c.tx_pending.appendSlice(self.allocator, "0\r\n\r\n");
                        c.close_after_send = true;
                        self.clearConnReq(c);
                        self.cancelDisconnectPoll(ci);
                    }
                },
                .anthropic_messages => {
                    if (piece.len > 0) {
                        try appendHttpChunkWith(self.allocator, &c.tx_pending, piece, struct {
                            fn run(txt: []const u8, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                                try api.appendAnthropicSseDelta(alloc, out, txt);
                            }
                        }.run);
                    }
                    if (d.finished) {
                        const stop_reason: []const u8 = if (std.mem.eql(u8, d.finish_reason, "stop")) "end_turn" else "max_tokens";
                        try appendHttpChunkWith(self.allocator, &c.tx_pending, .{ d.completion_tokens, stop_reason }, struct {
                            fn run(ctx: anytype, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
                                try api.appendAnthropicSseStop(alloc, out, ctx[0], ctx[1]);
                            }
                        }.run);
                        try c.tx_pending.appendSlice(self.allocator, "0\r\n\r\n");
                        c.close_after_send = true;
                        self.clearConnReq(c);
                        self.cancelDisconnectPoll(ci);
                    }
                },
                else => {},
            }
            if (self.prof) |p| p.onSseEnqueue(d.req_id, c.tx_pending.items.len);
            try self.markDirty(ci);
        } else {
            try c.stream_text_acc.appendSlice(self.allocator, piece);
            if (d.finished) {
                if (c.stream_dec) |*sd| {
                    const rem = try sd.flush();
                    defer self.allocator.free(rem);
                    try c.stream_text_acc.appendSlice(self.allocator, rem);
                }
                const json_body = switch (c.route) {
                    .completions => try api.formatCompletionJson(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens, d.finish_reason),
                    .chat_completions => if (c.audio_acc.items.len > 0)
                        try api.formatChatCompletionAudioJson(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, c.audio_acc.items, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens, d.finish_reason)
                    else
                        try api.formatChatCompletionJson(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, d.prompt_tokens, d.completion_tokens, d.cached_prompt_tokens, d.finish_reason),
                    .anthropic_messages => try api.formatAnthropicMessageJson(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, d.prompt_tokens, d.completion_tokens, if (std.mem.eql(u8, d.finish_reason, "stop")) "end_turn" else "max_tokens"),
                    else => return,
                };
                defer self.allocator.free(json_body);
                const http_resp = try formatHttpJsonResponse(self.allocator, "200 OK", json_body, c.keep_alive);
                defer self.allocator.free(http_resp);
                try c.tx_pending.appendSlice(self.allocator, http_resp);
                c.close_after_send = !c.keep_alive;
                self.clearConnReq(c);
                self.cancelDisconnectPoll(ci);
                if (self.prof) |p| p.onSseEnqueue(d.req_id, c.tx_pending.items.len);
                try self.markDirty(ci);
            }
        }
    }

    fn drainEngineEvents(self: *IoUringHttpServer, local_events: *std.ArrayList(EngineEvent)) !void {
        self.io_mu.lock();
        const err_opt = self.worker_err;
        self.worker_err = null;
        std.mem.swap(std.ArrayList(EngineEvent), local_events, &self.outbox);
        self.io_mu.unlock();
        defer local_events.clearRetainingCapacity();

        if (err_opt) |e| return e;
        defer self.flushDirtySends();

        for (local_events.items) |ev| {
            switch (ev) {
                .enqueued => |eq| {
                    if (eq.conn_idx < self.conns.len) {
                        const c = &self.conns[eq.conn_idx];
                        if (c.in_use and !c.closing and c.gen == eq.conn_gen) {
                            self.onRequestEnqueued(eq.conn_idx, eq.req_id, true) catch {
                                self.postCancel(eq.req_id);
                                self.clearConnReq(c);
                                self.beginCloseConn(eq.conn_idx);
                            };
                            continue;
                        }
                    }
                    self.postCancel(eq.req_id);
                },
                .enqueue_err => |ee| {
                    if (ee.conn_idx < self.conns.len) {
                        var c = &self.conns[ee.conn_idx];
                        if (c.in_use and !c.closing and c.gen == ee.conn_gen) {
                            c.enqueue_pending = false;
                            self.handleApiError(ee.conn_idx, ee.err);
                        }
                    }
                },
                .delta => |d| {
                    try self.processSingleDelta(d);
                },
            }
        }
    }

    fn engineWorkerFn(self: *IoUringHttpServer, stop_flag: *std.atomic.Value(bool)) void {
        var local_cmds = std.ArrayList(EngineCmd).empty;
        defer {
            for (local_cmds.items) |*cmd| {
                switch (cmd.*) {
                    .enqueue => |*ec| {
                        self.allocator.free(ec.prompt_ids);
                        for (ec.images) |*im| im.deinit();
                        if (ec.images.len > 0) self.allocator.free(ec.images);
                    },
                    .cancel => {},
                }
            }
            local_cmds.deinit(self.allocator);
        }
        var local_events = std.ArrayList(EngineEvent).empty;
        defer {
            for (local_events.items) |ev| switch (ev) {
                .delta => |d| if (d.audio) |a| self.allocator.free(a),
                else => {},
            };
            local_events.deinit(self.allocator);
        }

        while (!self.worker_stop.load(.acquire) and !stop_flag.load(.acquire)) {
            const ev_seq = self.worker_event.seq.load(.acquire);

            self.io_mu.lock();
            std.mem.swap(std.ArrayList(EngineCmd), &local_cmds, &self.inbox);
            self.io_mu.unlock();

            for (local_cmds.items) |cmd| {
                switch (cmd) {
                    .cancel => |rid| {
                        _ = self.engine.cancelRequest(rid);
                    },
                    .enqueue => |ec| {
                        defer self.allocator.free(ec.prompt_ids);
                        if (self.engine.enqueue(ec.prompt_ids, ec.images, ec.sampling, ec.eos_id)) |rid| {
                            local_events.append(self.allocator, .{ .enqueued = .{
                                .conn_idx = ec.conn_idx,
                                .conn_gen = ec.conn_gen,
                                .req_id = rid,
                            } }) catch {};
                        } else |err| {
                            for (ec.images) |*im| @constCast(im).deinit();
                            if (ec.images.len > 0) self.allocator.free(ec.images);
                            local_events.append(self.allocator, .{ .enqueue_err = .{
                                .conn_idx = ec.conn_idx,
                                .conn_gen = ec.conn_gen,
                                .err = err,
                            } }) catch {};
                        }
                    },
                }
            }
            local_cmds.clearRetainingCapacity();

            if (self.engine.hasActiveWork()) {
                const stepped = self.engine.step() catch |err| {
                    self.io_mu.lock();
                    self.worker_err = err;
                    self.io_mu.unlock();
                    self.notifyHttpLoop();
                    return;
                };
                if (stepped) {
                    if (self.engine.takeDeltas(self.allocator)) |deltas| {
                        defer self.allocator.free(deltas);
                        for (deltas) |d| {
                            local_events.append(self.allocator, .{ .delta = d }) catch {};
                        }
                    } else |err| {
                        self.io_mu.lock();
                        self.worker_err = err;
                        self.io_mu.unlock();
                        self.notifyHttpLoop();
                        return;
                    }
                }
            }

            const snap = self.engine.snapshotMetrics();
            const had_events = local_events.items.len > 0;
            self.io_mu.lock();
            self.metrics_cache = snap;
            if (had_events) {
                self.outbox.appendSlice(self.allocator, local_events.items) catch {};
            }
            const more_inbox = (self.inbox.items.len > 0);
            self.io_mu.unlock();
            local_events.clearRetainingCapacity();

            if (had_events) {
                self.notifyHttpLoop();
            }

            if (!more_inbox and !self.engine.hasActiveWork() and
                !self.worker_stop.load(.acquire) and !stop_flag.load(.acquire))
            {
                self.worker_event.wait(ev_seq);
            }
        }
    }

    pub fn run(self: *IoUringHttpServer, stop_flag: *std.atomic.Value(bool)) !void {
        try self.armAccept();
        try self.armWake();

        self.io_mu.lock();
        self.metrics_cache = self.engine.snapshotMetrics();
        self.worker_err = null;
        self.io_mu.unlock();
        self.worker_stop.store(false, .release);
        self.worker_active = true;

        const worker_thr = try std.Thread.spawn(.{}, engineWorkerFn, .{ self, stop_flag });
        defer {
            self.worker_stop.store(true, .release);
            self.worker_event.notify();
            worker_thr.join();
            self.worker_active = false;
        }

        var local_events = std.ArrayList(EngineEvent).empty;
        defer {
            for (local_events.items) |ev| switch (ev) {
                .delta => |d| if (d.audio) |a| self.allocator.free(a),
                else => {},
            };
            local_events.deinit(self.allocator);
        }

        var cqes: [64]linux.io_uring_cqe = undefined;
        var idle_ts = linux.kernel_timespec{ .sec = 0, .nsec = 5_000_000 }; // 5 ms wakeup when idle

        while (!stop_flag.load(.acquire)) {
            if (!self.timeout_armed) {
                _ = self.ring.timeout(SOCK_TAG_TIMEOUT, &idle_ts, 0, 0) catch {};
                self.timeout_armed = true;
            }
            _ = self.ring.submit() catch |err| switch (err) {
                error.SignalInterrupt => 0,
                else => return err,
            };

            const n_cqe = self.ring.copy_cqes(&cqes, 1) catch |err| switch (err) {
                error.SignalInterrupt => 0,
                else => return err,
            };

            for (cqes[0..n_cqe]) |cqe| {
                const tag = cqe.user_data;
                if (tag == SOCK_TAG_TIMEOUT) {
                    self.timeout_armed = false;
                    continue;
                } else if (tag == SOCK_TAG_CANCEL_IGNORE) {
                    continue;
                } else if (tag == SOCK_TAG_WAKE) {
                    self.wake_armed = false;
                    try self.armWake();
                    continue;
                } else if (tag == SOCK_TAG_ACCEPT) {
                    self.accept_armed = false;
                    if (cqe.res >= 0) {
                        const cfd: linux.fd_t = @intCast(cqe.res);
                        const one: u32 = 1;
                        _ = linux.setsockopt(cfd, linux.IPPROTO.TCP, linux.TCP.NODELAY, std.mem.asBytes(&one), @sizeOf(u32));

                        var slot_opt: ?usize = null;
                        for (self.conns, 0..) |c, ci| {
                            if (!c.in_use) {
                                slot_opt = ci;
                                break;
                            }
                        }
                        if (slot_opt) |ci| {
                            const rx_mem = self.allocator.alloc(u8, RX_INIT_CAP) catch null;
                            if (rx_mem) |buf| {
                                const gen = self.next_gen;
                                self.next_gen +%= 1;
                                if (self.next_gen == 0) self.next_gen = 1;
                                self.conns[ci] = .{
                                    .in_use = true,
                                    .gen = gen,
                                    .fd = cfd,
                                    .rx_buf = buf,
                                };
                                self.armRecv(ci) catch self.beginCloseConn(ci);
                            } else {
                                _ = linux.close(cfd);
                            }
                        } else {
                            _ = linux.close(cfd);
                        }
                    }
                    try self.armAccept();
                } else if (tag >= (@as(u64, 1) << 48)) {
                    const op: u8 = @intCast((tag >> 48) & 0xFF);
                    const gen: u32 = @intCast((tag >> 16) & 0xFFFF_FFFF);
                    const ci: usize = @intCast(tag & 0xFFFF);
                    if (ci >= self.conns.len) continue;
                    var c = &self.conns[ci];
                    if (!c.in_use or c.gen != gen) continue;

                    switch (op) {
                        OP_RECV => {
                            c.recv_armed = false;
                            if (c.closing) {
                                self.tryFinalizeClose(ci);
                                continue;
                            }
                            if (cqe.res <= 0) {
                                self.beginCloseConn(ci);
                                continue;
                            }
                            c.rx_len += @intCast(cqe.res);

                            while (c.in_use and !c.closing and c.rx_len > 0) {
                                const pr = parseHttpRequestWithLimits(c.rx_buf[0..c.rx_len], self.max_header_bytes, self.max_body_bytes) catch |err| {
                                    switch (err) {
                                        error.PayloadTooLarge => {
                                            self.http_err_413 += 1;
                                            self.sendErrorResponse(ci, "413 Content Too Large", "payload_too_large", "request body exceeds configured limit");
                                        },
                                        error.HeadersTooLarge => {
                                            self.http_err_400 += 1;
                                            self.sendErrorResponse(ci, "400 Bad Request", "invalid_request_error", "HTTP headers exceed configured limit");
                                        },
                                        error.MalformedHttp => {
                                            self.http_err_400 += 1;
                                            self.sendErrorResponse(ci, "400 Bad Request", "invalid_request_error", "malformed HTTP request");
                                        },
                                    }
                                    c.rx_len = 0;
                                    c.rx_expected_total = 0;
                                    break;
                                };
                                if (!pr.complete) {
                                    c.rx_expected_total = pr.expected_total_bytes;
                                    break;
                                }
                                c.rx_expected_total = 0;

                                var handle_failed = false;
                                self.handleCompleteRequest(ci, pr) catch |err| {
                                    handle_failed = true;
                                    self.handleApiError(ci, err);
                                };
                                if (handle_failed) {
                                    c.rx_len = 0;
                                    break;
                                }
                                if (pr.total_consumed < c.rx_len) {
                                    const rem = c.rx_len - pr.total_consumed;
                                    std.mem.copyForwards(u8, c.rx_buf[0..rem], c.rx_buf[pr.total_consumed..c.rx_len]);
                                    c.rx_len = rem;
                                } else {
                                    c.rx_len = 0;
                                }
                            }
                            if (c.in_use and !c.closing and !c.close_after_send and c.req_id == 0 and !c.enqueue_pending) {
                                self.armRecv(ci) catch |err| {
                                    if (err == error.PayloadTooLarge) {
                                        self.http_err_413 += 1;
                                        self.sendErrorResponse(ci, "413 Content Too Large", "payload_too_large", "request exceeds receive buffer limit");
                                    } else {
                                        self.beginCloseConn(ci);
                                    }
                                };
                            }
                        },
                        OP_SEND => {
                            c.send_armed = false;
                            if (c.closing) {
                                self.tryFinalizeClose(ci);
                                continue;
                            }
                            if (cqe.res <= 0) {
                                self.beginCloseConn(ci);
                                continue;
                            }
                            c.tx_off += @intCast(cqe.res);
                            self.armSend(ci) catch self.beginCloseConn(ci);
                        },
                        OP_POLL => {
                            c.poll_armed = false;
                            if (c.closing) {
                                self.tryFinalizeClose(ci);
                                continue;
                            }
                            const ecanceled: i32 = -@as(i32, @backingInt(linux.E.CANCELED));
                            if (cqe.res != ecanceled) {
                                self.beginCloseConn(ci);
                            }
                        },
                        else => {},
                    }
                }
            }

            try self.drainEngineEvents(&local_events);
        }
    }
};

// ---------------------------------------------------------------------------
// Live Loopback E2E Server Test Harness (--test-server)
// ---------------------------------------------------------------------------

const ClientTestCtx = struct {
    port: u16,
    stop_flag: *std.atomic.Value(bool),
    has_vcn: bool = false,
    vision_max_images: usize = 16,
    max_body_bytes: usize = MAX_BODY_BYTES,
    served_model_name: []const u8 = "inkling-2-mini",
    default_eos_id: ?u32 = null,
    image_token_id: u32 = DEFAULT_IMAGE_TOKEN_ID,
    err_flag: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    passed_checks: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
};

fn connectLoopback(port: u16) !linux.fd_t {
    const s_rc = linux.socket(linux.AF.INET, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, linux.IPPROTO.TCP);
    if (linux.errno(s_rc) != .SUCCESS) return error.SocketFailed;
    const fd: linux.fd_t = @intCast(s_rc);
    errdefer _ = linux.close(fd);

    const sa = linux.sockaddr.in{
        .family = linux.AF.INET,
        .port = std.mem.nativeToBig(u16, port),
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    if (linux.errno(linux.connect(fd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in))) != .SUCCESS) return error.ConnectFailed;
    return fd;
}

fn tcpExchange(allocator: std.mem.Allocator, port: u16, req_bytes: []const u8, expect_substr: []const u8) ![]u8 {
    const fd = try connectLoopback(port);
    defer _ = linux.close(fd);

    try writeAllFd(fd, req_bytes);

    var resp = std.ArrayList(u8).empty;
    errdefer resp.deinit(allocator);
    var tmp: [4096]u8 = undefined;
    var tries: usize = 0;
    while (tries < 4000) : (tries += 1) {
        const rrc = linux.read(fd, &tmp, tmp.len);
        const er = linux.errno(rrc);
        if (er != .SUCCESS) return error.ReadFailed;
        if (rrc == 0) break;
        try resp.appendSlice(allocator, tmp[0..rrc]);
    }
    if (std.mem.indexOf(u8, resp.items, expect_substr) == null) return error.AssertionFailed;
    return try resp.toOwnedSlice(allocator);
}

fn clientDisconnectMidStream(allocator: std.mem.Allocator, port: u16) !void {
    const fd = try connectLoopback(port);
    const body = "{\"model\":\"inkling-2-mini\",\"prompt\":\"Stream cancel check\",\"max_tokens\":64,\"temperature\":0,\"stream\":true}";
    const req = try std.fmt.allocPrint(allocator, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body });
    defer allocator.free(req);
    try writeAllFd(fd, req);

    var hdr_buf = std.ArrayList(u8).empty;
    defer hdr_buf.deinit(allocator);
    var tmp: [1024]u8 = undefined;
    while (hdr_buf.items.len < 4096) {
        const rrc = linux.read(fd, &tmp, tmp.len);
        if (linux.errno(rrc) != .SUCCESS or rrc == 0) break;
        try hdr_buf.appendSlice(allocator, tmp[0..rrc]);
        if (std.mem.indexOf(u8, hdr_buf.items, "HTTP/1.1 200 OK") != null) break;
    }
    _ = linux.close(fd);
    if (std.mem.indexOf(u8, hdr_buf.items, "HTTP/1.1 200 OK") == null) return error.AssertionFailed;
}

fn clientTestThreadFn(ctx: *ClientTestCtx) void {
    defer ctx.stop_flag.store(true, .release);
    const alloc = std.heap.page_allocator;

    // 1. GET /health
    const r1 = tcpExchange(alloc, ctx.port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "\"zero_rocm\":true") catch {
        ctx.err_flag.store(1, .release);
        return;
    };
    alloc.free(r1);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 2. GET /v1/models
    const r2 = tcpExchange(alloc, ctx.port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", ctx.served_model_name) catch {
        ctx.err_flag.store(2, .release);
        return;
    };
    alloc.free(r2);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 3. POST /v1/completions with >600 KiB body (exercises growable RX buffer past 512 KiB)
    const pad_len: usize = 620 * 1024;
    const c_core = "{\"model\":\"inkling-2-mini\",\"prompt\":\"Hello HIX2\",\"max_tokens\":4,\"temperature\":0,\"stream\":false}";
    const c_body = alloc.alloc(u8, pad_len + c_core.len) catch {
        ctx.err_flag.store(3, .release);
        return;
    };
    defer alloc.free(c_body);
    @memset(c_body[0..pad_len], ' ');
    @memcpy(c_body[pad_len..], c_core);
    const c_req = std.fmt.allocPrint(alloc, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ c_body.len, c_body }) catch {
        ctx.err_flag.store(3, .release);
        return;
    };
    defer alloc.free(c_req);
    const r3 = tcpExchange(alloc, ctx.port, c_req, "\"object\":\"text_completion\"") catch {
        ctx.err_flag.store(4, .release);
        return;
    };
    alloc.free(r3);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 4. POST /v1/chat/completions (streaming SSE + multimodal image_url -> Queue 1 ViT)
    const ppm_raw = "P6\n1 1\n255\n\x40\x80\xC0";
    var b64_buf: [64]u8 = undefined;
    const b64 = std.base64.standard.Encoder.encode(&b64_buf, ppm_raw);
    const mm_body = std.fmt.allocPrint(alloc, "{{\"model\":\"inkling-2-mini\",\"stream\":true,\"stream_options\":{{\"include_usage\":true}},\"max_tokens\":4,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"See \"}},{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/x-portable-pixmap;base64,{s}\"}}}}]}}]}}", .{b64}) catch {
        ctx.err_flag.store(5, .release);
        return;
    };
    defer alloc.free(mm_body);
    const mm_req = std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ mm_body.len, mm_body }) catch {
        ctx.err_flag.store(6, .release);
        return;
    };
    defer alloc.free(mm_req);
    const r4 = tcpExchange(alloc, ctx.port, mm_req, "\"cached_tokens\":") catch {
        ctx.err_flag.store(7, .release);
        return;
    };
    if (std.mem.indexOf(u8, r4, "data: [DONE]") == null) {
        alloc.free(r4);
        ctx.err_flag.store(7, .release);
        return;
    }
    alloc.free(r4);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 5. POST /v1/chat/completions (streaming SSE + video_url 2-frame MJPEG/PPM -> VCN + Queue 1 ViT)
    const vid_body = if (ctx.has_vcn) blk_v: {
        var mjpeg_raw: [vcn.TEST_JPEG_64X64.len * 2]u8 = undefined;
        @memcpy(mjpeg_raw[0..vcn.TEST_JPEG_64X64.len], &vcn.TEST_JPEG_64X64);
        @memcpy(mjpeg_raw[vcn.TEST_JPEG_64X64.len..], &vcn.TEST_JPEG_64X64);
        const enc_len = std.base64.standard.Encoder.calcSize(mjpeg_raw.len);
        const mjpeg_b64 = alloc.alloc(u8, enc_len) catch {
            ctx.err_flag.store(8, .release);
            return;
        };
        defer alloc.free(mjpeg_b64);
        _ = std.base64.standard.Encoder.encode(mjpeg_b64, &mjpeg_raw);
        break :blk_v std.fmt.allocPrint(
            alloc,
            "{{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":4,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"video_url\",\"video_url\":{{\"url\":\"data:video/x-motion-jpeg;base64,{s}\"}}}},{{\"type\":\"text\",\"text\":\"Clip\"}}]}}]}}",
            .{mjpeg_b64},
        ) catch {
            ctx.err_flag.store(8, .release);
            return;
        };
    } else std.fmt.allocPrint(
        alloc,
        "{{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":4,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"video_url\",\"video_url\":{{\"frames\":[\"data:image/x-portable-pixmap;base64,{s}\",\"data:image/x-portable-pixmap;base64,{s}\"]}}}},{{\"type\":\"text\",\"text\":\"Clip\"}}]}}]}}",
        .{ b64, b64 },
    ) catch {
        ctx.err_flag.store(8, .release);
        return;
    };
    defer alloc.free(vid_body);
    const vid_req = std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ vid_body.len, vid_body }) catch {
        ctx.err_flag.store(9, .release);
        return;
    };
    defer alloc.free(vid_req);
    const r5 = tcpExchange(alloc, ctx.port, vid_req, "data: [DONE]") catch {
        ctx.err_flag.store(10, .release);
        return;
    };
    alloc.free(r5);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 6. POST /v1/messages (Anthropic SSE stream)
    const a_body = "{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":4,\"system\":\"Be brief\",\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]}";
    const a_req = std.fmt.allocPrint(alloc, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ a_body.len, a_body }) catch {
        ctx.err_flag.store(11, .release);
        return;
    };
    defer alloc.free(a_req);
    const r6 = tcpExchange(alloc, ctx.port, a_req, "event: message_stop") catch {
        ctx.err_flag.store(12, .release);
        return;
    };
    alloc.free(r6);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 7. Malformed JSON -> HTTP 400
    const bad_json = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9\r\nConnection: close\r\n\r\n{not-json";
    const r7 = tcpExchange(alloc, ctx.port, bad_json, "HTTP/1.1 400 Bad Request") catch {
        ctx.err_flag.store(13, .release);
        return;
    };
    alloc.free(r7);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 8. Oversized Content-Length -> HTTP 413
    const too_big = std.fmt.allocPrint(alloc, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{{}}", .{ctx.max_body_bytes + 1024}) catch {
        ctx.err_flag.store(14, .release);
        return;
    };
    defer alloc.free(too_big);
    const r8 = tcpExchange(alloc, ctx.port, too_big, "HTTP/1.1 413 Content Too Large") catch {
        ctx.err_flag.store(14, .release);
        return;
    };
    alloc.free(r8);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 9. Corrupt base64/image -> HTTP 422
    const bad_img_body = "{\"model\":\"inkling-2-mini\",\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AAAA\"}}]}]}";
    const bad_img_req = std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ bad_img_body.len, bad_img_body }) catch {
        ctx.err_flag.store(15, .release);
        return;
    };
    defer alloc.free(bad_img_req);
    const r9 = tcpExchange(alloc, ctx.port, bad_img_req, "HTTP/1.1 422 Unprocessable Entity") catch {
        ctx.err_flag.store(16, .release);
        return;
    };
    alloc.free(r9);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 10. Mid-stream client disconnect cancellation + Prometheus GET /metrics check
    clientDisconnectMidStream(alloc, ctx.port) catch {
        ctx.err_flag.store(17, .release);
        return;
    };
    var cancelled_ok = false;
    var poll_i: usize = 0;
    while (poll_i < 25) : (poll_i += 1) {
        const req_ts = linux.timespec{ .sec = 0, .nsec = 25_000_000 };
        _ = linux.nanosleep(&req_ts, null);
        const rm = tcpExchange(alloc, ctx.port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "hix2_requests_cancelled_total") catch continue;
        defer alloc.free(rm);
        const has_cancel = std.mem.indexOf(u8, rm, "hix2_requests_cancelled_total 1") != null;
        const has_400 = std.mem.indexOf(u8, rm, "hix2_http_errors_total{code=\"400\"} 1") != null;
        const has_413 = std.mem.indexOf(u8, rm, "hix2_http_errors_total{code=\"413\"} 1") != null;
        const has_422 = std.mem.indexOf(u8, rm, "hix2_http_errors_total{code=\"422\"} 1") != null;
        const has_vis = std.mem.indexOf(u8, rm, "hix2_vision_calls_total 2") != null;
        const has_vcn_dec = !ctx.has_vcn or std.mem.indexOf(u8, rm, "hix2_vcn_decodes_total 2") != null;
        if (has_cancel and has_400 and has_413 and has_422 and has_vis and has_vcn_dec) {
            cancelled_ok = true;
            break;
        }
    }
    if (!cancelled_ok) {
        ctx.err_flag.store(18, .release);
        return;
    }
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 11. Non-blocking GET /health & GET /metrics while a streaming SSE completion is mid-generation
    {
        const s_fd = connectLoopback(ctx.port) catch {
            ctx.err_flag.store(19, .release);
            return;
        };
        defer _ = linux.close(s_fd);
        const s_body = "{\"model\":\"inkling-2-mini\",\"prompt\":\"Async HTTP test\",\"max_tokens\":16,\"temperature\":0,\"stream\":true}";
        const s_req = std.fmt.allocPrint(alloc, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ s_body.len, s_body }) catch {
            ctx.err_flag.store(19, .release);
            return;
        };
        defer alloc.free(s_req);
        writeAllFd(s_fd, s_req) catch {
            ctx.err_flag.store(19, .release);
            return;
        };
        var acc = std.ArrayList(u8).empty;
        defer acc.deinit(alloc);
        var tmp_b: [2048]u8 = undefined;
        while (acc.items.len < 8192) {
            const rc = linux.read(s_fd, &tmp_b, tmp_b.len);
            if (linux.errno(rc) != .SUCCESS or rc == 0) break;
            acc.appendSlice(alloc, tmp_b[0..rc]) catch {};
            if (std.mem.indexOf(u8, acc.items, "HTTP/1.1 200 OK") != null) break;
        }
        const rh = tcpExchange(alloc, ctx.port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "\"zero_rocm\":true") catch {
            ctx.err_flag.store(20, .release);
            return;
        };
        alloc.free(rh);
        const rm2 = tcpExchange(alloc, ctx.port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "hix2_requests_active") catch {
            ctx.err_flag.store(21, .release);
            return;
        };
        alloc.free(rm2);
        while (true) {
            const rc = linux.read(s_fd, &tmp_b, tmp_b.len);
            if (linux.errno(rc) != .SUCCESS or rc == 0) break;
            acc.appendSlice(alloc, tmp_b[0..rc]) catch {};
        }
        if (std.mem.indexOf(u8, acc.items, "data: [DONE]") == null) {
            ctx.err_flag.store(22, .release);
            return;
        }
        _ = ctx.passed_checks.fetchAdd(1, .acq_rel);
    }

    // 12. Concurrent 2-client overlapping SSE streams
    {
        const fd_c = connectLoopback(ctx.port) catch {
            ctx.err_flag.store(23, .release);
            return;
        };
        defer _ = linux.close(fd_c);
        const fd_d = connectLoopback(ctx.port) catch {
            ctx.err_flag.store(23, .release);
            return;
        };
        defer _ = linux.close(fd_d);

        const ca_body = "{\"model\":\"inkling-2-mini\",\"prompt\":\"Concurrent A\",\"max_tokens\":6,\"temperature\":0,\"stream\":true}";
        const cb_body = "{\"model\":\"inkling-2-mini\",\"prompt\":\"Concurrent B\",\"max_tokens\":6,\"temperature\":0,\"stream\":true}";
        const req_c = std.fmt.allocPrint(alloc, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ ca_body.len, ca_body }) catch {
            ctx.err_flag.store(23, .release);
            return;
        };
        defer alloc.free(req_c);
        const req_d = std.fmt.allocPrint(alloc, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ cb_body.len, cb_body }) catch {
            ctx.err_flag.store(23, .release);
            return;
        };
        defer alloc.free(req_d);

        writeAllFd(fd_c, req_c) catch {
            ctx.err_flag.store(24, .release);
            return;
        };
        writeAllFd(fd_d, req_d) catch {
            ctx.err_flag.store(24, .release);
            return;
        };

        var rc_buf = std.ArrayList(u8).empty;
        defer rc_buf.deinit(alloc);
        var rd_buf = std.ArrayList(u8).empty;
        defer rd_buf.deinit(alloc);
        var tmp_s: [2048]u8 = undefined;
        while (true) {
            const n = linux.read(fd_c, &tmp_s, tmp_s.len);
            if (linux.errno(n) != .SUCCESS or n == 0) break;
            rc_buf.appendSlice(alloc, tmp_s[0..n]) catch {};
        }
        while (true) {
            const n = linux.read(fd_d, &tmp_s, tmp_s.len);
            if (linux.errno(n) != .SUCCESS or n == 0) break;
            rd_buf.appendSlice(alloc, tmp_s[0..n]) catch {};
        }
        if (std.mem.indexOf(u8, rc_buf.items, "data: [DONE]") == null or std.mem.indexOf(u8, rd_buf.items, "data: [DONE]") == null) {
            ctx.err_flag.store(25, .release);
            return;
        }
        _ = ctx.passed_checks.fetchAdd(1, .acq_rel);
    }

    // 13. Oversized multimodal count (> vision_max_images) -> HTTP 422 without head-of-line deadlock
    {
        const over_n = ctx.vision_max_images + 1;
        var ob_buf = std.ArrayList(u8).empty;
        defer ob_buf.deinit(alloc);
        ob_buf.appendSlice(alloc, "{\"model\":\"inkling-2-mini\",\"max_tokens\":2,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"frames\":[") catch {
            ctx.err_flag.store(26, .release);
            return;
        };
        for (0..over_n) |fi| {
            if (fi > 0) ob_buf.append(alloc, ',') catch {
                ctx.err_flag.store(26, .release);
                return;
            };
            ob_buf.appendSlice(alloc, "\"data:image/x-portable-pixmap;base64,") catch {
                ctx.err_flag.store(26, .release);
                return;
            };
            ob_buf.appendSlice(alloc, b64) catch {
                ctx.err_flag.store(26, .release);
                return;
            };
            ob_buf.append(alloc, '"') catch {
                ctx.err_flag.store(26, .release);
                return;
            };
        }
        ob_buf.appendSlice(alloc, "]}}]}]}") catch {
            ctx.err_flag.store(26, .release);
            return;
        };
        const over_req = std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ ob_buf.items.len, ob_buf.items }) catch {
            ctx.err_flag.store(26, .release);
            return;
        };
        defer alloc.free(over_req);
        const r13 = tcpExchange(alloc, ctx.port, over_req, "HTTP/1.1 422 Unprocessable Entity") catch {
            ctx.err_flag.store(27, .release);
            return;
        };
        alloc.free(r13);
        const r13_h = tcpExchange(alloc, ctx.port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "\"zero_rocm\":true") catch {
            ctx.err_flag.store(27, .release);
            return;
        };
        alloc.free(r13_h);
        _ = ctx.passed_checks.fetchAdd(1, .acq_rel);
    }

    // 14. Radix cache isolation for identical-prompt multimodal requests with distinct images
    {
        const rm_pre = tcpExchange(alloc, ctx.port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "hix2_radix_hits_total") catch {
            ctx.err_flag.store(28, .release);
            return;
        };
        defer alloc.free(rm_pre);

        var img_a_rgb: [320 * 240 * 3]u8 = undefined;
        var img_b_rgb: [320 * 240 * 3]u8 = undefined;
        @memset(img_a_rgb[0..], 24);
        @memset(img_b_rgb[0..], 220);
        const png_a = mm.encodeStoredRgbPng(alloc, &img_a_rgb, 320, 240) catch {
            ctx.err_flag.store(28, .release);
            return;
        };
        defer alloc.free(png_a);
        const png_b = mm.encodeStoredRgbPng(alloc, &img_b_rgb, 320, 240) catch {
            ctx.err_flag.store(28, .release);
            return;
        };
        defer alloc.free(png_b);

        const pa_b64 = alloc.alloc(u8, std.base64.standard.Encoder.calcSize(png_a.len)) catch {
            ctx.err_flag.store(28, .release);
            return;
        };
        defer alloc.free(pa_b64);
        _ = std.base64.standard.Encoder.encode(pa_b64, png_a);
        const pb_b64 = alloc.alloc(u8, std.base64.standard.Encoder.calcSize(png_b.len)) catch {
            ctx.err_flag.store(28, .release);
            return;
        };
        defer alloc.free(pb_b64);
        _ = std.base64.standard.Encoder.encode(pb_b64, png_b);

        for ([_][]const u8{ pa_b64, pb_b64 }) |b64_img| {
            const body_i = std.fmt.allocPrint(alloc, "{{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":2,\"temperature\":0,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/png;base64,{s}\"}}}},{{\"type\":\"text\",\"text\":\"Same question about distinct image\"}}]}}]}}", .{b64_img}) catch {
                ctx.err_flag.store(28, .release);
                return;
            };
            defer alloc.free(body_i);
            const req_i = std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body_i.len, body_i }) catch {
                ctx.err_flag.store(28, .release);
                return;
            };
            defer alloc.free(req_i);
            const resp_i = tcpExchange(alloc, ctx.port, req_i, "data: [DONE]") catch {
                ctx.err_flag.store(29, .release);
                return;
            };
            alloc.free(resp_i);
        }
        const rm_post = tcpExchange(alloc, ctx.port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "hix2_radix_hits_total 0") catch {
            ctx.err_flag.store(30, .release);
            return;
        };
        alloc.free(rm_post);
        _ = ctx.passed_checks.fetchAdd(1, .acq_rel);
    }

    // 15. Back-to-back 4-socket concurrent JPEG + PPM multimodal batch (verifies q1_vis_pending sync + CPU JPEG fallback on --vcn off)
    {
        const j_b64 = alloc.alloc(u8, std.base64.standard.Encoder.calcSize(vcn.TEST_JPEG_64X64.len)) catch {
            ctx.err_flag.store(31, .release);
            return;
        };
        defer alloc.free(j_b64);
        _ = std.base64.standard.Encoder.encode(j_b64, &vcn.TEST_JPEG_64X64);

        const jb = std.fmt.allocPrint(alloc, "{{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":2,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/jpeg;base64,{s}\"}}}},{{\"type\":\"text\",\"text\":\"Conc jpeg\"}}]}}]}}", .{j_b64}) catch {
            ctx.err_flag.store(31, .release);
            return;
        };
        defer alloc.free(jb);
        const jr = std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ jb.len, jb }) catch {
            ctx.err_flag.store(31, .release);
            return;
        };
        defer alloc.free(jr);

        var fds: [4]linux.fd_t = undefined;
        var opened: usize = 0;
        defer for (fds[0..opened]) |fd_x| {
            _ = linux.close(fd_x);
        };
        for (0..4) |si| {
            fds[si] = connectLoopback(ctx.port) catch {
                ctx.err_flag.store(31, .release);
                return;
            };
            opened += 1;
            const req_bytes = if ((si & 1) == 0) jr else mm_req;
            writeAllFd(fds[si], req_bytes) catch {
                ctx.err_flag.store(31, .release);
                return;
            };
        }
        var tmp_s: [2048]u8 = undefined;
        for (fds) |fd_s| {
            var rb = std.ArrayList(u8).empty;
            defer rb.deinit(alloc);
            while (true) {
                const n = linux.read(fd_s, &tmp_s, tmp_s.len);
                if (linux.errno(n) != .SUCCESS or n == 0) break;
                rb.appendSlice(alloc, tmp_s[0..n]) catch {};
            }
            if (std.mem.indexOf(u8, rb.items, "data: [DONE]") == null) {
                ctx.err_flag.store(32, .release);
                return;
            }
        }
        _ = ctx.passed_checks.fetchAdd(1, .acq_rel);
    }
}

pub fn runLoopbackChecks(
    allocator: std.mem.Allocator,
    engine_backend: backend_mod.EngineBackend,
    tok: ?*const tok_mod.BpeTokenizer,
    srv_cfg: ServerConfig,
    has_vcn: bool,
    out: anytype,
) !u16 {
    var srv = try IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, engine_backend, tok, srv_cfg);
    defer srv.deinit();

    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = ClientTestCtx{
        .port = srv.bound_port,
        .stop_flag = &stop_flag,
        .has_vcn = has_vcn,
        .vision_max_images = if (srv.model_info.vision_max_images > 0) srv.model_info.vision_max_images else 16,
        .max_body_bytes = srv.max_body_bytes,
        .served_model_name = srv_cfg.served_model_name,
    };
    const thr = try std.Thread.spawn(.{}, clientTestThreadFn, .{&ctx});
    try srv.run(&stop_flag);
    thr.join();

    const err_code = ctx.err_flag.load(.acquire);
    const checks = ctx.passed_checks.load(.acquire);
    if (err_code != 0 or checks != 15) {
        try out.print("FAIL io_uring_server loopback: err={d} checks={d}/15\n", .{ err_code, checks });
        return error.VerificationFailed;
    }
    return srv.bound_port;
}

test "HTTP/1.1 parser handles partial, complete, and hardened error Content-Length frames" {
    const partial = try parseHttpRequest("POST /v1/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\nabc");
    try std.testing.expect(!partial.complete);
    try std.testing.expectEqual(@as(usize, 57), partial.expected_total_bytes);

    const full = try parseHttpRequest("POST /v1/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\nhelloextra");
    try std.testing.expect(full.complete);
    try std.testing.expectEqualStrings("POST", full.method);
    try std.testing.expectEqualStrings("/v1/completions", full.target);
    try std.testing.expectEqualStrings("hello", full.body);

    try std.testing.expectError(error.PayloadTooLarge, parseHttpRequest("POST /v1/completions HTTP/1.1\r\nContent-Length: 999999999\r\n\r\n{}"));
    try std.testing.expectError(error.MalformedHttp, parseHttpRequest("POST /v1/completions HTTP/1.1\r\nContent-Length: nope\r\n\r\n{}"));

    const huge_hdr: [MAX_HEADER_BYTES + 1]u8 = @splat('A');
    try std.testing.expectError(error.HeadersTooLarge, parseHttpRequest(&huge_hdr));

    try std.testing.expectError(error.HeadersTooLarge, parseHttpRequestWithLimits("GET /health HTTP/1.1\r\nX-Pad: 12345\r\n\r\n", 16, 1024));
    try std.testing.expectError(error.PayloadTooLarge, parseHttpRequestWithLimits("POST /v1/completions HTTP/1.1\r\nContent-Length: 2048\r\n\r\n{}", 4096, 1024));
    const sc = try (ServerConfig{ .max_conns = 64, .max_header_bytes = 8192, .max_body_bytes = 4 * 1024 * 1024 }).validate();
    try std.testing.expectEqual(@as(usize, 8192 + 4 * 1024 * 1024), sc.maxRxBytes());
    try std.testing.expectError(error.InvalidArgs, (ServerConfig{ .max_conns = 0 }).validate());
}

test "IoUringHttpServer serves GPU telemetry on GET /metrics when sampler is attached" {
    if (comptime @import("builtin").os.tag != .linux) return;

    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const root_path = try std.fmt.allocPrint(allocator, "/tmp/hix2_http_tel_ut_{d}", .{linux.getpid()});
    defer allocator.free(root_path);
    std.Io.Dir.cwd().deleteTree(io, root_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, root_path) catch {};

    const dev_dir = try std.fmt.allocPrint(allocator, "{s}/renderD128/device", .{root_path});
    defer allocator.free(dev_dir);
    const hw_dir = try std.fmt.allocPrint(allocator, "{s}/hwmon/hwmon7", .{dev_dir});
    defer allocator.free(hw_dir);
    try std.Io.Dir.cwd().createDirPath(io, hw_dir);

    const files = [_]struct { dir: []const u8, name: []const u8, body: []const u8 }{
        .{ .dir = hw_dir, .name = "temp1_label", .body = "edge\n" },
        .{ .dir = hw_dir, .name = "temp1_input", .body = "44000\n" },
        .{ .dir = dev_dir, .name = "mem_info_vram_used", .body = "1073741824\n" },
    };
    for (files) |f| {
        const pz = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ f.dir, f.name }, 0);
        defer allocator.free(pz);
        const rc = linux.open(pz.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
        try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(rc));
        const fd: linux.fd_t = @intCast(rc);
        _ = linux.write(fd, f.body.ptr, f.body.len);
        _ = linux.close(fd);
    }

    const targets = [_]telemetry.GpuTarget{
        .{ .gpu_index = 0, .drm_render_minor = 128 },
    };
    var sampler = try telemetry.GpuTelemetrySampler.initWithSysfsRoot(allocator, &targets, root_path);
    defer sampler.deinit();

    sampler.notifyScrape();
    const direct_snap = sampler.snapshot();
    const direct_body = try api.formatPrometheusMetrics(allocator, .{ .gpu_telemetry = direct_snap });
    defer allocator.free(direct_body);
    try std.testing.expect(std.mem.indexOf(u8, direct_body, "hix2_gpu_temp_celsius{gpu=\"0\",render=\"renderD128\",sensor=\"edge\"} 44.000") != null);
    try std.testing.expect(std.mem.indexOf(u8, direct_body, "hix2_gpu_vram_used_bytes{gpu=\"0\",render=\"renderD128\"} 1073741824") != null);

    const DummyEngine = struct {
        pub fn enqueue(_: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) !u64 {
            return 1;
        }
        pub fn cancelRequest(_: *@This(), _: u64) bool {
            return false;
        }
        pub fn step(_: *@This()) !bool {
            return false;
        }
        pub fn takeDeltas(_: *@This(), alloc: std.mem.Allocator) ![]backend_mod.TokenDelta {
            return try alloc.alloc(backend_mod.TokenDelta, 0);
        }
        pub fn hasActiveWork(_: *const @This()) bool {
            return false;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) backend_mod.ModelInfo {
            return .{};
        }
        pub fn clearRadixCache(_: *@This()) void {}
    };
    var dummy = DummyEngine{};
    const backend = backend_mod.EngineBackend.from(DummyEngine, &dummy);

    var srv = IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, backend, null, .{
        .telemetry_sampler = &sampler,
    }) catch |err| switch (err) {
        error.PermissionDenied, error.SystemOutdated => return,
        else => return err,
    };
    defer srv.deinit();

    const Ctx = struct {
        port: u16,
        stop_flag: *std.atomic.Value(bool),
        ok: std.atomic.Value(bool) = .init(false),
        fn run(c: *@This()) void {
            defer c.stop_flag.store(true, .release);
            const resp = tcpExchange(
                std.heap.page_allocator,
                c.port,
                "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                "hix2_gpu_temp_celsius{gpu=\"0\",render=\"renderD128\",sensor=\"edge\"} 44.000",
            ) catch return;
            defer std.heap.page_allocator.free(resp);
            if (std.mem.indexOf(u8, resp, "hix2_gpu_vram_used_bytes{gpu=\"0\",render=\"renderD128\"} 1073741824") != null) {
                c.ok.store(true, .release);
            }
        }
    };
    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = Ctx{ .port = srv.bound_port, .stop_flag = &stop_flag };
    const thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
    try srv.run(&stop_flag);
    thr.join();
    try std.testing.expect(ctx.ok.load(.acquire));
}
