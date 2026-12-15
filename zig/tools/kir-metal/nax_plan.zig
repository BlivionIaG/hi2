//! HIX2-KIR-METAL NAX GEMM/Hessian tile planner.
//!
//! Pure and deterministic: the selector allocates nothing, reads no globals,
//! clock, or randomness, and returns the same plan for the same problem and
//! capability inputs. Non-NAX targets are routed to the explicit scalar
//! fallback kernel and never silently select the NAX kernel.

const std = @import("std");
const targets = @import("targets.zig");

/// Kernel flags shared with kernels/metal/quant/hessian_gemm.metal.
pub const kernel_flag_accumulate: u32 = 1;
pub const kernel_flag_transpose_left: u32 = 2;

/// Matrix product problem for the Hessian/GEMM kernel.
///
/// C = (transpose_left ? A^T : A) * B, optionally C = C + product.
/// - NN (transpose_left=false): A row-major [m, k], B row-major [k, n].
/// - TN (transpose_left=true):  A row-major [k, m], B row-major [k, n].
/// Hessian H = X^T X uses TN with A = B = X stored row-major [samples, k]:
/// m = n = k_features, k = samples.
pub const TileProblem = struct {
    m: u32,
    n: u32,
    k: u32,
    transpose_left: bool = false,
    accumulate: bool = false,
};

/// Capability assumptions used to admit the Metal 4 NAX tensor path.
pub const M5Capabilities = struct {
    simd_width: u32,
    max_threads_per_threadgroup: u32,
    threadgroup_memory_bytes: u32,
    has_metal4: bool,
    has_nax: bool,
    has_simdgroup_matrix: bool,
};

pub const m5_capabilities = capabilitiesFromTarget(targets.apple_m5);

pub fn capabilitiesFromTarget(spec: targets.TargetSpec) M5Capabilities {
    return .{
        .simd_width = spec.simd_width,
        .max_threads_per_threadgroup = spec.max_threads_per_threadgroup,
        .threadgroup_memory_bytes = spec.threadgroup_memory_bytes,
        .has_metal4 = spec.has_metal4,
        .has_nax = spec.has_nax,
        .has_simdgroup_matrix = spec.has_simdgroup_matrix,
    };
}

// Tile/launch contract shared with kernels/metal/quant/hessian_gemm.metal.
pub const nax_tile_m: u32 = 64;
pub const nax_tile_n: u32 = 32;
pub const nax_tile_k: u32 = 16;
pub const nax_simdgroups: u32 = 4;
pub const fallback_tile_m: u32 = 16;
pub const fallback_tile_n: u32 = 16;
pub const fallback_tile_k: u32 = 16;
pub const fallback_threads: u32 = 256;
pub const fallback_shared_bytes: u32 =
    (fallback_tile_m * fallback_tile_k + fallback_tile_k * fallback_tile_n) * @sizeOf(f32);

pub const nax_kernel_name = "kir_metal_hessian_gemm_nax";
pub const fallback_kernel_name = "kir_metal_hessian_gemm_fallback";

pub const Path = enum { nax_tensor, fallback_scalar };

pub const FallbackReason = enum {
    none,
    metal4_unavailable,
    nax_unavailable,
    simd_width_unsupported,
    threadgroup_unsupported,
};

pub const Plan = struct {
    path: Path,
    uses_nax: bool,
    fallback_reason: FallbackReason,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    /// Reduction-dimension chunk consumed per inner kernel step.
    k_block: u32,
    threads_per_threadgroup: u32,
    simdgroups: u32,
    /// Threadgroups along M; both kernels read this from tgid.y.
    grid_m: u32,
    /// Threadgroups along N; both kernels read this from tgid.x.
    grid_n: u32,
    k_blocks: u32,
    kernel_flags: u32,
    kernel_name: []const u8,
};

pub const PlanError = error{ InvalidProblem, UnsupportedCapability };

fn ceilDiv(n: u32, d: u32) PlanError!u32 {
    const q = (@as(u64, n) + @as(u64, d) - 1) / @as(u64, d);
    if (q > std.math.maxInt(u32)) return error.InvalidProblem;
    return @intCast(q);
}

/// True only when Metal 4 tensor ops and NAX are both advertised for the
/// launch geometry assumed by the NAX kernel (four 32-wide SIMD groups).
pub fn supportsNax(caps: M5Capabilities) bool {
    return caps.has_metal4 and caps.has_nax and caps.simd_width == 32 and
        caps.max_threads_per_threadgroup >= nax_simdgroups * caps.simd_width;
}

fn fallbackReason(caps: M5Capabilities) FallbackReason {
    if (!caps.has_metal4) return .metal4_unavailable;
    if (!caps.has_nax) return .nax_unavailable;
    if (caps.simd_width != 32) return .simd_width_unsupported;
    return .threadgroup_unsupported;
}

/// Pure deterministic selector: same (problem, caps) always yields the same plan.
/// Missing Metal 4 or NAX capability always selects the explicit scalar fallback.
pub fn selectPlan(problem: TileProblem, caps: M5Capabilities) PlanError!Plan {
    if (problem.m == 0 or problem.n == 0 or problem.k == 0) return error.InvalidProblem;

    const flags: u32 = (if (problem.accumulate) kernel_flag_accumulate else 0) |
        (if (problem.transpose_left) kernel_flag_transpose_left else 0);

    var path: Path = .nax_tensor;
    var reason: FallbackReason = .none;
    var tile_m: u32 = nax_tile_m;
    var tile_n: u32 = nax_tile_n;
    var tile_k: u32 = nax_tile_k;
    var k_block: u32 = nax_tile_k;
    var threads: u32 = nax_simdgroups * 32;
    var simdgroups: u32 = nax_simdgroups;
    var kernel_name: []const u8 = nax_kernel_name;

    if (!supportsNax(caps)) {
        path = .fallback_scalar;
        reason = fallbackReason(caps);
        if (caps.max_threads_per_threadgroup < fallback_threads or
            caps.threadgroup_memory_bytes < fallback_shared_bytes)
        {
            return error.UnsupportedCapability;
        }
        tile_m = fallback_tile_m;
        tile_n = fallback_tile_n;
        tile_k = fallback_tile_k;
        k_block = fallback_tile_k;
        threads = fallback_threads;
        simdgroups = if (caps.simd_width == 0) 0 else threads / caps.simd_width;
        kernel_name = fallback_kernel_name;
    }

    return .{
        .path = path,
        .uses_nax = path == .nax_tensor,
        .fallback_reason = reason,
        .tile_m = tile_m,
        .tile_n = tile_n,
        .tile_k = tile_k,
        .k_block = k_block,
        .threads_per_threadgroup = threads,
        .simdgroups = simdgroups,
        .grid_m = try ceilDiv(problem.m, tile_m),
        .grid_n = try ceilDiv(problem.n, tile_n),
        .k_blocks = try ceilDiv(problem.k, k_block),
        .kernel_flags = flags,
        .kernel_name = kernel_name,
    };
}

/// Convenience selector for the assumed Apple M5 target.
pub fn selectM5Plan(problem: TileProblem) PlanError!Plan {
    return selectPlan(problem, m5_capabilities);
}

test "M5 plan uses deterministic NAX tile and threadgroup geometry" {
    const problem = TileProblem{ .m = 4096, .n = 4096, .k = 4096, .transpose_left = true, .accumulate = true };
    const a = try selectPlan(problem, m5_capabilities);
    const b = try selectPlan(problem, m5_capabilities);

    try std.testing.expect(a.path == b.path);
    try std.testing.expect(a.fallback_reason == b.fallback_reason);
    try std.testing.expect(a.uses_nax == b.uses_nax);
    try std.testing.expectEqual(a.tile_m, b.tile_m);
    try std.testing.expectEqual(a.tile_n, b.tile_n);
    try std.testing.expectEqual(a.tile_k, b.tile_k);
    try std.testing.expectEqual(a.k_block, b.k_block);
    try std.testing.expectEqual(a.threads_per_threadgroup, b.threads_per_threadgroup);
    try std.testing.expectEqual(a.simdgroups, b.simdgroups);
    try std.testing.expectEqual(a.grid_m, b.grid_m);
    try std.testing.expectEqual(a.grid_n, b.grid_n);
    try std.testing.expectEqual(a.k_blocks, b.k_blocks);
    try std.testing.expectEqual(a.kernel_flags, b.kernel_flags);
    try std.testing.expectEqualStrings(a.kernel_name, b.kernel_name);

    try std.testing.expect(a.uses_nax);
    try std.testing.expect(a.path == .nax_tensor);
    try std.testing.expect(a.fallback_reason == .none);
    try std.testing.expectEqual(@as(u32, 64), a.tile_m);
    try std.testing.expectEqual(@as(u32, 32), a.tile_n);
    try std.testing.expectEqual(@as(u32, 16), a.tile_k);
    try std.testing.expectEqual(@as(u32, 16), a.k_block);
    try std.testing.expectEqual(@as(u32, 128), a.threads_per_threadgroup);
    try std.testing.expectEqual(@as(u32, 4), a.simdgroups);
    try std.testing.expectEqual(@as(u32, 64), a.grid_m);
    try std.testing.expectEqual(@as(u32, 128), a.grid_n);
    try std.testing.expectEqual(@as(u32, 256), a.k_blocks);
    try std.testing.expectEqual(kernel_flag_accumulate | kernel_flag_transpose_left, a.kernel_flags);
    try std.testing.expectEqualStrings(nax_kernel_name, a.kernel_name);
}

test "non-NAX capabilities never select NAX" {
    var no_nax = m5_capabilities;
    no_nax.has_nax = false;
    const fallback = try selectPlan(.{ .m = 64, .n = 64, .k = 64 }, no_nax);

    try std.testing.expect(!fallback.uses_nax);
    try std.testing.expect(fallback.path == .fallback_scalar);
    try std.testing.expect(fallback.fallback_reason == .nax_unavailable);
    try std.testing.expectEqualStrings(fallback_kernel_name, fallback.kernel_name);
    try std.testing.expectEqual(@as(u32, 16), fallback.tile_m);
    try std.testing.expectEqual(@as(u32, 16), fallback.tile_n);
    try std.testing.expectEqual(@as(u32, 16), fallback.tile_k);
    try std.testing.expectEqual(@as(u32, 256), fallback.threads_per_threadgroup);
    try std.testing.expectEqual(@as(u32, 4), fallback.grid_m);
    try std.testing.expectEqual(@as(u32, 4), fallback.grid_n);
    try std.testing.expectEqual(@as(u32, 4), fallback.k_blocks);

    var no_metal4 = m5_capabilities;
    no_metal4.has_metal4 = false;
    const metal4_fallback = try selectPlan(.{ .m = 64, .n = 64, .k = 64 }, no_metal4);
    try std.testing.expect(!metal4_fallback.uses_nax);
    try std.testing.expect(metal4_fallback.path == .fallback_scalar);
    try std.testing.expect(metal4_fallback.fallback_reason == .metal4_unavailable);
    try std.testing.expectEqualStrings(fallback_kernel_name, metal4_fallback.kernel_name);
}
