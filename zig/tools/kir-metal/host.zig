//! Native Zig host for HIX2-KIR-METAL kernels.
//! Dispatches via the C-ABI Objective-C shim in metal_host.m:
//!   kir-metal-host <viterbi|fwht128> <kernel.metal> [threadgroups]

const std = @import("std");

const kir_metal_buffer_read: u32 = 1 << 0;
const kir_metal_buffer_write: u32 = 1 << 1;

const KirMetalBuffer = extern struct {
    index: u32,
    flags: u32,
    data: *anyopaque,
    length: usize,
};

extern fn kir_metal_dispatch_file(
    msl_path: [*:0]const u8,
    kernel_name: [*:0]const u8,
    buffers: [*]const KirMetalBuffer,
    buffer_count: usize,
    threads_per_threadgroup: u32,
    threadgroups: u32,
    error_buf: [*]u8,
    error_cap: usize,
) c_int;

const Mode = enum {
    viterbi,
    fwht128,

    fn kernelName(self: Mode) [*:0]const u8 {
        return switch (self) {
            .viterbi => "kir_metal_viterbi_u24_k2p5",
            .fwht128 => "kir_metal_fwht128",
        };
    }

    fn threadsPerThreadgroup(self: Mode) u32 {
        return switch (self) {
            .viterbi => 256,
            .fwht128 => 128,
        };
    }

    fn defaultThreadgroups(self: Mode) u32 {
        return switch (self) {
            .viterbi => 1,
            .fwht128 => 2,
        };
    }

    fn elementsPerGroup(self: Mode) usize {
        return switch (self) {
            .viterbi => 256,
            .fwht128 => 128,
        };
    }
};

fn parseMode(arg: []const u8) ?Mode {
    if (std.mem.eql(u8, arg, "viterbi") or std.mem.eql(u8, arg, "viterbi_u24_k2p5")) return .viterbi;
    if (std.mem.eql(u8, arg, "fwht128") or std.mem.eql(u8, arg, "fwht")) return .fwht128;
    return null;
}

fn printUsage(out: *std.Io.Writer) !void {
    try out.writeAll(
        \\Usage: kir-metal-host <viterbi|fwht128> <kernel.metal> [threadgroups]
        \\  viterbi  dispatch kir_metal_viterbi_u24_k2p5 (256 threads/group)
        \\  fwht128  dispatch kir_metal_fwht128 (128 threads/group)
        \\
    );
}

fn deterministicTileValue(i: usize) f32 {
    const x: f64 = @floatFromInt(i);
    const value: f64 = @sin(x * 0.13) * 4.0 + @cos(x * 0.031) * 2.0;
    return @floatCast(value);
}

fn dispatch(
    mode: Mode,
    msl_path: [:0]const u8,
    buffers: []const KirMetalBuffer,
    threadgroups: u32,
    err_out: *std.Io.Writer,
) !u8 {
    var error_buf: [1024]u8 = undefined;
    error_buf[0] = 0;
    const rc = kir_metal_dispatch_file(
        msl_path.ptr,
        mode.kernelName(),
        buffers.ptr,
        buffers.len,
        mode.threadsPerThreadgroup(),
        threadgroups,
        error_buf[0..].ptr,
        error_buf.len,
    );
    if (rc != 0) {
        const msg = std.mem.sliceTo(&error_buf, 0);
        const text: []const u8 = if (msg.len != 0) msg else "unknown Metal error";
        try err_out.print("Metal dispatch failed (code {d}): {s}\n", .{ rc, text });
        return 1;
    }
    return 0;
}

fn printViterbi(
    out: *std.Io.Writer,
    src: []const f32,
    q: []const i8,
    words: []const u32,
) !void {
    var err: f64 = 0;
    for (src, q) |s, value| {
        const d = @as(f64, s) - @as(f64, @floatFromInt(value));
        err += d * d;
    }
    const mse = err / @as(f64, @floatFromInt(q.len));
    const head_len = if (q.len < 8) q.len else 8;

    try out.writeAll("metal ok q=[");
    for (q[0..head_len], 0..) |value, i| {
        if (i != 0) try out.writeAll(", ");
        try out.print("{d}", .{value});
    }
    try out.print("] words0={x:0>8} mse={d:.6}\n", .{ words[0], mse });

    try out.writeAll("q=[");
    for (q, 0..) |value, i| {
        if (i != 0) try out.writeByte(',');
        try out.print("{d}", .{value});
    }
    try out.writeAll("]\nwords=[");
    for (words, 0..) |word, i| {
        if (i != 0) try out.writeByte(',');
        try out.print("{x:0>8}", .{word});
    }
    try out.writeAll("]\n");
}

fn printFwht(out: *std.Io.Writer, dst: []const f32) !void {
    const head_len = if (dst.len < 8) dst.len else 8;
    try out.writeAll("metal ok mode=fwht128 dst=[");
    for (dst[0..head_len], 0..) |value, i| {
        if (i != 0) try out.writeAll(", ");
        try out.print("{d:.6}", .{value});
    }
    try out.writeAll("]\ndst=[");
    for (dst, 0..) |value, i| {
        if (i != 0) try out.writeByte(',');
        try out.print("{d:.6}", .{value});
    }
    try out.writeAll("]\n");
}

pub fn main(init: std.process.Init) !u8 {
    const alloc = init.gpa;
    const io = init.io;

    var stdout_buf: [8192]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    const out = &stdout_w.interface;
    defer out.flush() catch {};

    var stderr_buf: [4096]u8 = undefined;
    var stderr_w = std.Io.File.stderr().writerStreaming(io, &stderr_buf);
    const err_out = &stderr_w.interface;
    defer err_out.flush() catch {};

    var args = std.process.Args.iterate(init.minimal.args);
    _ = args.next();

    var mode_opt: ?[]const u8 = null;
    var msl_opt: ?[:0]const u8 = null;
    var groups_opt: ?u32 = null;
    var positional: [4][:0]const u8 = undefined;
    var npos: usize = 0;

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try printUsage(out);
            return 0;
        } else if (std.mem.eql(u8, arg, "--mode")) {
            mode_opt = args.next() orelse {
                try err_out.writeAll("missing value for --mode\n");
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--msl")) {
            msl_opt = args.next() orelse {
                try err_out.writeAll("missing value for --msl\n");
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--threadgroups") or std.mem.eql(u8, arg, "-g")) {
            const raw = args.next() orelse {
                try err_out.writeAll("missing value for --threadgroups\n");
                return 2;
            };
            groups_opt = std.fmt.parseInt(u32, raw, 10) catch {
                try err_out.writeAll("invalid threadgroup count\n");
                return 2;
            };
        } else if (arg.len > 0 and arg[0] == '-') {
            try err_out.print("unknown option: {s}\n", .{arg});
            try printUsage(err_out);
            return 2;
        } else {
            if (npos >= positional.len) {
                try err_out.writeAll("too many arguments\n");
                try printUsage(err_out);
                return 2;
            }
            positional[npos] = arg;
            npos += 1;
        }
    }

    for (positional[0..npos]) |arg| {
        if (mode_opt == null) {
            if (parseMode(arg) != null) {
                mode_opt = arg;
                continue;
            }
        }
        if (msl_opt == null) {
            msl_opt = arg;
            continue;
        }
        if (groups_opt == null) {
            groups_opt = std.fmt.parseInt(u32, arg, 10) catch {
                try err_out.print("invalid threadgroup count: {s}\n", .{arg});
                return 2;
            };
            continue;
        }
        try err_out.writeAll("too many positional arguments\n");
        try printUsage(err_out);
        return 2;
    }

    const mode = if (mode_opt) |mode_arg| parseMode(mode_arg) orelse {
        try err_out.print("unknown mode: {s}\n", .{mode_arg});
        try printUsage(err_out);
        return 2;
    } else {
        try err_out.writeAll("missing mode (viterbi or fwht128)\n");
        try printUsage(err_out);
        return 2;
    };
    const msl_path = msl_opt orelse {
        try err_out.writeAll("missing MSL path\n");
        try printUsage(err_out);
        return 2;
    };
    const threadgroups = groups_opt orelse mode.defaultThreadgroups();
    if (threadgroups == 0) {
        try err_out.writeAll("threadgroup count must be positive\n");
        return 2;
    }

    const total_elems = @as(usize, threadgroups) * mode.elementsPerGroup();
    const src = try alloc.alloc(f32, total_elems);
    defer alloc.free(src);
    for (src, 0..) |*value, i| {
        value.* = deterministicTileValue(i);
    }

    switch (mode) {
        .viterbi => {
            const q = try alloc.alloc(i8, total_elems);
            defer alloc.free(q);
            @memset(q, 0);

            const word_count = @as(usize, threadgroups) * 20;
            const words = try alloc.alloc(u32, word_count);
            defer alloc.free(words);
            @memset(words, 0);

            var buffers = [_]KirMetalBuffer{
                .{
                    .index = 0,
                    .flags = kir_metal_buffer_read,
                    .data = @ptrCast(&src[0]),
                    .length = src.len * @sizeOf(f32),
                },
                .{
                    .index = 1,
                    .flags = kir_metal_buffer_write,
                    .data = @ptrCast(&q[0]),
                    .length = q.len * @sizeOf(i8),
                },
                .{
                    .index = 2,
                    .flags = kir_metal_buffer_write,
                    .data = @ptrCast(&words[0]),
                    .length = words.len * @sizeOf(u32),
                },
            };
            const rc = try dispatch(mode, msl_path, buffers[0..], threadgroups, err_out);
            if (rc != 0) return rc;
            try printViterbi(out, src, q, words);
        },
        .fwht128 => {
            const dst = try alloc.alloc(f32, total_elems);
            defer alloc.free(dst);
            @memset(dst, 0);

            var buffers = [_]KirMetalBuffer{
                .{
                    .index = 0,
                    .flags = kir_metal_buffer_read,
                    .data = @ptrCast(&src[0]),
                    .length = src.len * @sizeOf(f32),
                },
                .{
                    .index = 1,
                    .flags = kir_metal_buffer_write,
                    .data = @ptrCast(&dst[0]),
                    .length = dst.len * @sizeOf(f32),
                },
            };
            const rc = try dispatch(mode, msl_path, buffers[0..], threadgroups, err_out);
            if (rc != 0) return rc;
            try printFwht(out, dst);
        },
    }
    return 0;
}
