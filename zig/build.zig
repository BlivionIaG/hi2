// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hi2 project
//! Thin root build wrapper delegating `zig build` and `zig build test` to
//! the native HI2 Zig quantizer at `tools/quantizer/`.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const build_cmd = b.addSystemCommand(&.{ b.graph.zig_exe, "build" });
    build_cmd.setCwd(b.path("tools/quantizer"));
    build_cmd.has_side_effects = true;
    b.getInstallStep().dependOn(&build_cmd.step);

    const test_step = b.step("test", "Run HI2 Zig quantizer tests");
    const test_cmd = b.addSystemCommand(&.{ b.graph.zig_exe, "build", "test", "--summary", "all" });
    test_cmd.setCwd(b.path("tools/quantizer"));
    test_cmd.has_side_effects = true;
    test_step.dependOn(&test_cmd.step);
}
