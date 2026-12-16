const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const mod = b.createModule(.{
        .root_source_file = b.path("targets.zig"),
        .target = target,
        .optimize = optimize,
    });
    const host_mod = b.createModule(.{
        .root_source_file = b.path("host.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    host_mod.addCSourceFile(.{
        .file = b.path("metal_host.m"),
        .flags = &.{ "-fobjc-arc", "-fblocks" },
        .language = .objective_c,
    });
    host_mod.linkFramework("Metal", .{ .needed = true });
    host_mod.linkFramework("Foundation", .{ .needed = true });
    host_mod.linkFramework("QuartzCore", .{ .needed = true });
    host_mod.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    const host_exe = b.addExecutable(.{ .name = "kir-metal-host", .root_module = host_mod });
    host_exe.use_llvm = true;
    b.installArtifact(host_exe);

    const tests = b.addTest(.{ .root_module = mod });
    const run = b.addRunArtifact(tests);
    const step = b.step("test", "Test kir-metal targets");
    step.dependOn(&run.step);
}
