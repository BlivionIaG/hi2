const std = @import("std");
const builtin = @import("builtin");
pub const kernels_isa = @import("kernels_isa.zig");

pub const KernelVTable = kernels_isa.KernelVTable;

pub const CpuIsa = enum {
    scalar,
    avx2,
    avx512,
};

pub const CpuCaps = struct {
    has_avx2: bool = false,
    has_fma: bool = false,
    has_f16c: bool = false,
    has_avx512f: bool = false,
    has_avx512bw: bool = false,
    has_avx512vl: bool = false,
    has_avx512dq: bool = false,
    has_avx512vnni: bool = false,
};

const CpuidRegs = struct {
    eax: u32,
    ebx: u32,
    ecx: u32,
    edx: u32,
};

fn cpuid(leaf: u32, subleaf: u32) CpuidRegs {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [eax] "={eax}" (eax),
          [ebx] "={ebx}" (ebx),
          [ecx] "={ecx}" (ecx),
          [edx] "={edx}" (edx),
        : [in_eax] "{eax}" (leaf),
          [in_ecx] "{ecx}" (subleaf),
    );
    return .{ .eax = eax, .ebx = ebx, .ecx = ecx, .edx = edx };
}

fn xgetbv0() u64 {
    var eax: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("xgetbv"
        : [eax] "={eax}" (eax),
          [edx] "={edx}" (edx),
        : [in_ecx] "{ecx}" (@as(u32, 0)),
    );
    return (@as(u64, edx) << 32) | @as(u64, eax);
}

pub fn detectCaps() CpuCaps {
    if (comptime builtin.cpu.arch != .x86_64) {
        return .{};
    }

    const leaf0 = cpuid(0, 0);
    const max_leaf = leaf0.eax;
    if (max_leaf < 1) return .{};

    const leaf1 = cpuid(1, 0);
    const has_osxsave = (leaf1.ecx & (@as(u32, 1) << 27)) != 0;
    const has_avx = (leaf1.ecx & (@as(u32, 1) << 28)) != 0;
    if (!has_osxsave or !has_avx) return .{};

    const xcr0 = xgetbv0();
    const ymm_os_ok = (xcr0 & 0x6) == 0x6;
    if (!ymm_os_ok) return .{};

    const zmm_os_ok = (xcr0 & 0xe6) == 0xe6;
    const has_fma = (leaf1.ecx & (@as(u32, 1) << 12)) != 0;
    const has_f16c = (leaf1.ecx & (@as(u32, 1) << 29)) != 0;

    var caps: CpuCaps = .{
        .has_fma = has_fma,
        .has_f16c = has_f16c,
    };

    if (max_leaf >= 7) {
        const leaf7 = cpuid(7, 0);
        caps.has_avx2 = (leaf7.ebx & (@as(u32, 1) << 5)) != 0;
        if (zmm_os_ok) {
            caps.has_avx512f = (leaf7.ebx & (@as(u32, 1) << 16)) != 0;
            caps.has_avx512dq = (leaf7.ebx & (@as(u32, 1) << 17)) != 0;
            caps.has_avx512bw = (leaf7.ebx & (@as(u32, 1) << 30)) != 0;
            caps.has_avx512vl = (leaf7.ebx & (@as(u32, 1) << 31)) != 0;
            caps.has_avx512vnni = (leaf7.ecx & (@as(u32, 1) << 11)) != 0;
        }
    }

    return caps;
}

pub fn parseCpuIsa(s: []const u8) !?CpuIsa {
    if (std.mem.eql(u8, s, "auto")) return null;
    if (std.mem.eql(u8, s, "scalar")) return .scalar;
    if (std.mem.eql(u8, s, "avx2")) return .avx2;
    if (std.mem.eql(u8, s, "avx512")) return .avx512;
    return error.InvalidArgs;
}

pub fn supportsIsa(caps: CpuCaps, isa: CpuIsa) bool {
    return switch (isa) {
        .scalar => true,
        .avx2 => caps.has_avx2 and caps.has_fma and caps.has_f16c,
        .avx512 => caps.has_avx512f and caps.has_avx512bw and caps.has_avx512vl and caps.has_avx512dq and caps.has_avx512vnni,
    };
}

pub fn resolveIsaFromCaps(caps: CpuCaps, requested: ?CpuIsa) !CpuIsa {
    if (requested) |req| {
        if (!supportsIsa(caps, req)) return error.Unsupported;
        return req;
    }
    if (supportsIsa(caps, .avx512)) return .avx512;
    if (supportsIsa(caps, .avx2)) return .avx2;
    return .scalar;
}

pub fn resolveIsa(requested: ?CpuIsa) !CpuIsa {
    return resolveIsaFromCaps(detectCaps(), requested);
}

const scalar_vt: KernelVTable = kernels_isa.makeVtable(4);
const fallback_avx2_vt: KernelVTable = kernels_isa.makeVtable(8);
const fallback_avx512_vt: KernelVTable = kernels_isa.makeVtable(16);

fn makeExternVtable(comptime suffix: []const u8) KernelVTable {
    var vt: KernelVTable = undefined;
    const ti = @typeInfo(KernelVTable).@"struct";
    inline for (ti.field_names, ti.field_types) |fname, FType| {
        @field(vt, fname) = @extern(FType, .{ .name = "hix2_cpu_" ++ fname ++ suffix });
    }
    return vt;
}

const ExternTables = struct {
    const avx2: KernelVTable = makeExternVtable("_avx2");
    const avx512: KernelVTable = makeExternVtable("_avx512");
};

const has_extern_simd: bool = (builtin.cpu.arch == .x86_64) and
    (!builtin.is_test or @hasDecl(@import("root"), "hix2_has_cpu_simd_objs"));

pub fn vtableFor(isa: CpuIsa) *const KernelVTable {
    if (comptime has_extern_simd) {
        return switch (isa) {
            .scalar => &scalar_vt,
            .avx2 => &ExternTables.avx2,
            .avx512 => &ExternTables.avx512,
        };
    } else if (comptime builtin.is_test) {
        return switch (isa) {
            .scalar => &scalar_vt,
            .avx2 => &fallback_avx2_vt,
            .avx512 => &fallback_avx512_vt,
        };
    } else {
        return &scalar_vt;
    }
}

test "parseCpuIsa and resolveIsaFromCaps" {
    try std.testing.expectEqual(@as(?CpuIsa, null), try parseCpuIsa("auto"));
    try std.testing.expectEqual(@as(?CpuIsa, .scalar), try parseCpuIsa("scalar"));
    try std.testing.expectEqual(@as(?CpuIsa, .avx2), try parseCpuIsa("avx2"));
    try std.testing.expectEqual(@as(?CpuIsa, .avx512), try parseCpuIsa("avx512"));
    try std.testing.expectError(error.InvalidArgs, parseCpuIsa("neon"));

    const empty_caps: CpuCaps = .{};
    try std.testing.expectEqual(CpuIsa.scalar, try resolveIsaFromCaps(empty_caps, null));
    try std.testing.expectEqual(CpuIsa.scalar, try resolveIsaFromCaps(empty_caps, .scalar));
    try std.testing.expectError(error.Unsupported, resolveIsaFromCaps(empty_caps, .avx2));
    try std.testing.expectError(error.Unsupported, resolveIsaFromCaps(empty_caps, .avx512));

    const avx2_caps: CpuCaps = .{ .has_avx2 = true, .has_fma = true, .has_f16c = true };
    try std.testing.expectEqual(CpuIsa.avx2, try resolveIsaFromCaps(avx2_caps, null));
    try std.testing.expectEqual(CpuIsa.avx2, try resolveIsaFromCaps(avx2_caps, .avx2));
    try std.testing.expectError(error.Unsupported, resolveIsaFromCaps(avx2_caps, .avx512));

    const incomplete_avx512: CpuCaps = .{
        .has_avx2 = true,
        .has_fma = true,
        .has_f16c = true,
        .has_avx512f = true,
        .has_avx512bw = true,
        .has_avx512vl = true,
        .has_avx512dq = false,
        .has_avx512vnni = true,
    };
    try std.testing.expectEqual(CpuIsa.avx2, try resolveIsaFromCaps(incomplete_avx512, null));
    try std.testing.expectError(error.Unsupported, resolveIsaFromCaps(incomplete_avx512, .avx512));

    const no_vnni_avx512: CpuCaps = .{
        .has_avx2 = true,
        .has_fma = true,
        .has_f16c = true,
        .has_avx512f = true,
        .has_avx512bw = true,
        .has_avx512vl = true,
        .has_avx512dq = true,
        .has_avx512vnni = false,
    };
    try std.testing.expectEqual(CpuIsa.avx2, try resolveIsaFromCaps(no_vnni_avx512, null));
    try std.testing.expectError(error.Unsupported, resolveIsaFromCaps(no_vnni_avx512, .avx512));

    const full_avx512: CpuCaps = .{
        .has_avx2 = true,
        .has_fma = true,
        .has_f16c = true,
        .has_avx512f = true,
        .has_avx512bw = true,
        .has_avx512vl = true,
        .has_avx512dq = true,
        .has_avx512vnni = true,
    };
    try std.testing.expectEqual(CpuIsa.avx512, try resolveIsaFromCaps(full_avx512, null));
    try std.testing.expectEqual(CpuIsa.avx512, try resolveIsaFromCaps(full_avx512, .avx512));
}

test "detectCaps and vtableFor scalar" {
    const caps = detectCaps();
    if (comptime builtin.cpu.arch != .x86_64) {
        try std.testing.expect(!caps.has_avx2);
        try std.testing.expect(!caps.has_avx512f);
        try std.testing.expectEqual(CpuIsa.scalar, try resolveIsa(null));
    }
    const vt = vtableFor(.scalar);
    const a = [_]f32{ 1.0, -2.0, 3.5, 4.0, 0.5 };
    const b = [_]f32{ 2.0, 1.5, -2.0, 0.25, 4.0 };
    const d = vt.dot_f32_f32(&a, &b, a.len);
    try std.testing.expectApproxEqAbs(@as(f32, -5.0), d, 1e-6);
}
