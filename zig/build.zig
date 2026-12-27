// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hi2 project
//! Thin root build wrapper delegating `zig build` and `zig build test` to
//! the native HI2 Zig quantizer at `tools/quantizer/`.

const std = @import("std");

pub fn build(b: *std.Build) void {
    // Register and validate the options accepted by tools/quantizer/build.zig.
    _ = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    _ = b.option(bool, "metal", "Enable Metal batch Viterbi by default on macOS CLI builds");

    const build_cmd = b.addSystemCommand(&.{ b.graph.zig_exe, "build" });
    appendForwardedOptions(b, build_cmd, optimize);
    build_cmd.setCwd(b.path("tools/quantizer"));
    build_cmd.has_side_effects = true;
    b.getInstallStep().dependOn(&build_cmd.step);

    const test_step = b.step("test", "Run HI2 Zig quantizer tests");
    const test_cmd = b.addSystemCommand(&.{ b.graph.zig_exe, "build", "test", "--summary", "all" });
    appendForwardedOptions(b, test_cmd, optimize);
    test_cmd.setCwd(b.path("tools/quantizer"));
    test_cmd.has_side_effects = true;
    test_step.dependOn(&test_cmd.step);
}

fn appendForwardedOptions(
    b: *std.Build,
    cmd: *std.Build.Step.Run,
    optimize: std.builtin.Optimize,
) void {
    const keys = [_][]const u8{ "target", "cpu", "ofmt", "dynamic-linker", "metal" };
    for (keys) |key| {
        const val = b.user_input_options.get(key) orelse continue;
        switch (val) {
            .flag => cmd.addArg(b.fmt("-D{s}", .{key})),
            .scalar => |s| cmd.addArg(b.fmt("-D{s}={s}", .{ key, s })),
            else => {},
        }
    }
    if (b.user_input_options.get("optimize")) |val| {
        if (val == .scalar) {
            cmd.addArg(b.fmt("-Doptimize={s}", .{val.scalar}));
        }
    } else if (b.graph.release_mode != .off) {
        cmd.addArg(b.fmt("-Doptimize={s}", .{@tagName(optimize)}));
    }
}
