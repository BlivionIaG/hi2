//! HIX2-KIR-METAL target capabilities.
//! Deliberately separate from RDNA: threadgroup memory, SIMD-group width,
//! and Metal 4 NAX are not RDNA concepts. Shared schema lives in kir_common.

const std = @import("std");

pub const Family = enum { apple };

pub const KernelKind = enum {
    fwht128,
    viterbi_u24,
    hessian_gemm,
    gptq_update,
};

pub const TargetSpec = struct {
    id: []const u8,
    family: Family,
    gpu_cores: u32,
    simd_width: u32,
    max_threads_per_threadgroup: u32,
    threadgroup_memory_bytes: u32,
    max_threadgroups_per_core: u32,
    has_metal4: bool,
    has_nax: bool,
    has_simdgroup_matrix: bool,
};

pub const apple_m5 = TargetSpec{
    .id = "apple-m5",
    .family = .apple,
    .gpu_cores = 0, // resolved from MTLDevice at runtime
    .simd_width = 32,
    .max_threads_per_threadgroup = 1024,
    .threadgroup_memory_bytes = 32 * 1024,
    .max_threadgroups_per_core = 0,
    .has_metal4 = true,
    .has_nax = true,
    .has_simdgroup_matrix = true,
};

pub const ALL_TARGETS = [_]TargetSpec{apple_m5};

pub fn forId(id: []const u8) ?TargetSpec {
    for (ALL_TARGETS) |t| if (std.mem.eql(u8, t.id, id)) return t;
    return null;
}

test "apple target advertises metal4 and nax" {
    try std.testing.expect(apple_m5.has_metal4);
    try std.testing.expect(apple_m5.has_nax);
    try std.testing.expectEqual(@as(u32, 32), apple_m5.simd_width);
}
