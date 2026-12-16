const std = @import("std");

const STD_FORBID_INSNS = [_][]const u8{
    "flat_load_|flat_store_",
    "v_movrel",
};

const KernelAuditSpec = struct {
    name: []const u8,
    max_vgprs: []const u8,
    require_insns: []const []const u8 = &.{},
    forbid_insns: []const []const u8 = &.{},
};

fn isSupportedRdnaArch(arch: []const u8) bool {
    const supported = [_][]const u8{
        "gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036",
        "gfx1100", "gfx1101", "gfx1102", "gfx1103",
    };
    for (supported) |s| {
        if (std.mem.eql(u8, arch, s)) return true;
    }
    return false;
}

fn pathExists(b: *std.Build, path: []const u8) bool {
    std.Io.Dir.cwd().access(b.graph.io, path, .{}) catch return false;
    return true;
}

fn isRocm72Root(b: *std.Build, root: []const u8) bool {
    const ver_path = b.fmt("{s}/.info/version", .{root});
    const ver = std.Io.Dir.cwd().readFileAlloc(b.graph.io, ver_path, b.allocator, .limited(64)) catch return false;
    const trimmed = std.mem.trim(u8, ver, " \t\r\n");
    return std.mem.startsWith(u8, trimmed, "7.2.") and pathExists(b, b.fmt("{s}/llvm/bin/clang", .{root}));
}

fn resolveDefaultRocmPath(b: *std.Build) []const u8 {
    // Prefer CI-matching ROCm 7.2.x (7.2.4..7.2.1) before falling back to /opt/rocm/core-7.14.
    const ci_roots = [_][]const u8{
        "/opt/rocm-7.2.4",
        "/opt/rocm-7.2.3",
        "/opt/rocm-7.2.2",
        "/opt/rocm-7.2.1",
    };
    for (ci_roots) |root| {
        if (pathExists(b, b.fmt("{s}/llvm/bin/clang", .{root}))) return root;
    }
    if (isRocm72Root(b, "/opt/rocm")) return "/opt/rocm";
    if (pathExists(b, "/opt/rocm/core-7.14/llvm/bin/clang")) return "/opt/rocm/core-7.14";
    if (pathExists(b, "/opt/rocm/llvm/bin/clang")) return "/opt/rocm";
    return "/opt/rocm/core-7.14";
}

fn resolveDefaultLlvmBin(b: *std.Build, rocm_path: []const u8) []const u8 {
    const derived = b.fmt("{s}/llvm/bin", .{rocm_path});
    if (pathExists(b, b.fmt("{s}/clang", .{derived}))) return derived;
    const default_root = resolveDefaultRocmPath(b);
    return b.fmt("{s}/llvm/bin", .{default_root});
}

fn detectHostGpuArch(b: *std.Build) ?[]const u8 {
    for (0..32) |node| {
        const gid_path = b.fmt("/sys/class/kfd/kfd/topology/nodes/{d}/gpu_id", .{node});
        const gid_raw = std.Io.Dir.cwd().readFileAlloc(b.graph.io, gid_path, b.allocator, .limited(64)) catch continue;
        const gpu_id = std.fmt.parseInt(u32, std.mem.trim(u8, gid_raw, " \t\r\n"), 10) catch continue;
        if (gpu_id == 0) continue;

        const prop_path = b.fmt("/sys/class/kfd/kfd/topology/nodes/{d}/properties", .{node});
        const props = std.Io.Dir.cwd().readFileAlloc(b.graph.io, prop_path, b.allocator, .limited(8192)) catch continue;
        var lines = std.mem.splitScalar(u8, props, '\n');
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (!std.mem.startsWith(u8, trimmed, "gfx_target_version")) continue;
            const val_str = std.mem.trim(u8, trimmed["gfx_target_version".len..], " \t");
            const v = std.fmt.parseInt(u32, val_str, 10) catch break;
            const arch = b.fmt("gfx{d}{x}{x}", .{ v / 10000, (v / 100) % 100, v % 100 });
            if (isSupportedRdnaArch(arch)) return arch;
        }
    }
    return null;
}

fn buildHostKirTool(b: *std.Build) *std.Build.Step.Compile {
    const kir_exe = b.addExecutable(.{
        .name = "kir",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/kir/main.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseFast,
        }),
    });
    kir_exe.use_llvm = true;
    return kir_exe;
}

fn buildHipHsacoModule(
    b: *std.Build,
    kir_exe: *std.Build.Step.Compile,
    llvm_bin: []const u8,
    rocm_path: []const u8,
    gpu_arch: []const u8,
    multi_arch: bool,
    src_rel: []const u8,
    stem: []const u8,
    isa_audit_step: *std.Build.Step,
    audits: []const KernelAuditSpec,
) std.Build.LazyPath {
    const clang = b.fmt("{s}/clang", .{llvm_bin});
    const llvm_mc = b.fmt("{s}/llvm-mc", .{llvm_bin});
    const ld_lld = b.fmt("{s}/ld.lld", .{llvm_bin});

    const s_cmd = b.addSystemCommand(&.{
        clang,
        "-x",
        "hip",
        "--cuda-device-only",
        b.fmt("--rocm-path={s}", .{rocm_path}),
        "-O3",
        b.fmt("--offload-arch={s}", .{gpu_arch}),
        "-S",
    });
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("abi"));
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("kernels/hip/common"));
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("kernels/hip/quant"));
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("kernels/hip/qwen4"));
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("kernels/hip/inkling2"));
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("kernels/hip/lfm3"));
    s_cmd.addArg("-Xclang");
    s_cmd.addArg("-dependency-file");
    s_cmd.addArg("-Xclang");
    _ = s_cmd.addDepFileOutputArg2(b.fmt("{s}_{s}.d", .{ gpu_arch, stem }), .{});
    s_cmd.addArg("-Xclang");
    s_cmd.addArg("-MT");
    s_cmd.addArg("-Xclang");
    s_cmd.addArg(b.fmt("{s}_{s}.s", .{ gpu_arch, stem }));
    s_cmd.addFileArg(b.path(src_rel));
    s_cmd.addArg("-o");
    const s_file = s_cmd.addOutputFileArg(b.fmt("{s}_{s}.s", .{ gpu_arch, stem }));

    const mc_cmd = b.addSystemCommand(&.{
        llvm_mc,
        "-triple",
        "amdgcn-amd-amdhsa",
        b.fmt("-mcpu={s}", .{gpu_arch}),
        "-filetype=obj",
    });
    mc_cmd.addFileArg(s_file);
    mc_cmd.addArg("-o");
    const obj_file = mc_cmd.addOutputFileArg(b.fmt("{s}_{s}.o", .{ gpu_arch, stem }));

    const ld_cmd = b.addSystemCommand(&.{ ld_lld, "-shared" });
    ld_cmd.addFileArg(obj_file);
    ld_cmd.addArg("-o");
    const hsaco_file = ld_cmd.addOutputFileArg(b.fmt("{s}_{s}.hsaco", .{ gpu_arch, stem }));

    const install_rel = if (multi_arch)
        b.fmt("{s}/{s}.hsaco", .{ gpu_arch, stem })
    else
        b.fmt("{s}.hsaco", .{stem});
    const install_step = b.addInstallFileWithDir(hsaco_file, .{ .custom = "hsaco" }, install_rel);
    for (audits) |aud| {
        const audit_cmd = b.addRunArtifact(kir_exe);
        audit_cmd.addArgs(&.{
            "check-isa",
            "--llvm-bin",
            llvm_bin,
            "--mcpu",
            gpu_arch,
            "--kernel",
            aud.name,
            "--max-vgprs",
            aud.max_vgprs,
        });
        for (aud.require_insns) |pat| {
            audit_cmd.addArgs(&.{ "--require-insn", pat });
        }
        for (STD_FORBID_INSNS) |pat| {
            audit_cmd.addArgs(&.{ "--forbid-insn", pat });
        }
        for (aud.forbid_insns) |pat| {
            if (std.mem.eql(u8, pat, "flat_load_|flat_store_") or
                std.mem.eql(u8, pat, "flat_load_") or
                std.mem.eql(u8, pat, "v_movrel")) continue;
            audit_cmd.addArgs(&.{ "--forbid-insn", pat });
        }
        audit_cmd.addArg("--hsaco");
        audit_cmd.addFileArg(hsaco_file);
        isa_audit_step.dependOn(&audit_cmd.step);
        install_step.step.dependOn(&audit_cmd.step);
    }
    b.getInstallStep().dependOn(&install_step.step);
    return hsaco_file;
}

fn resolveTargetArches(b: *std.Build, raw_arch: []const u8) []const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    if (std.mem.eql(u8, raw_arch, "auto")) {
        list.append(b.allocator, detectHostGpuArch(b) orelse "gfx1030") catch @panic("OOM");
        return list.toOwnedSlice(b.allocator) catch @panic("OOM");
    }
    const expanded = if (std.mem.eql(u8, raw_arch, "both")) "gfx1030,gfx1100" else raw_arch;
    var it = std.mem.splitScalar(u8, expanded, ',');
    while (it.next()) |tok| {
        const arch = std.mem.trim(u8, tok, " \t");
        if (arch.len == 0) {
            std.debug.panic("Empty arch in -Dgpu-arch={s}", .{raw_arch});
        }
        if (!isSupportedRdnaArch(arch)) {
            std.debug.panic("Unsupported -Dgpu-arch={s} (expected auto, both, or comma-separated gfx1030..gfx1036, gfx1100..gfx1103)", .{arch});
        }
        for (list.items) |prev| {
            if (std.mem.eql(u8, prev, arch)) {
                std.debug.panic("Duplicate arch '{s}' in -Dgpu-arch={s}", .{ arch, raw_arch });
            }
        }
        list.append(b.allocator, arch) catch @panic("OOM");
    }
    if (list.items.len == 0) {
        std.debug.panic("Empty -Dgpu-arch={s}", .{raw_arch});
    }
    return list.toOwnedSlice(b.allocator) catch @panic("OOM");
}

fn buildAllHipModulesForArch(
    b: *std.Build,
    kir_exe: *std.Build.Step.Compile,
    llvm_bin: []const u8,
    rocm_path: []const u8,
    gpu_arch: []const u8,
    multi_arch: bool,
    isa_audit_step: *std.Build.Step,
) std.Build.LazyPath {
    const is_rdna3 = std.mem.startsWith(u8, gpu_arch, "gfx11");
    const DOT2_F16 = "v_dot2c_f32_f16|v_dot2_f32_f16|v_dot2acc_f32_f16";
    const DOT4_I8 = "v_dot4c_i32_i8|v_dot4_i32_i8|v_dot4_i32_iu8";
    const DOT8_I4 = "v_dot8_i32_i4";
    const WMMA_F16 = "v_wmma_f32_16x16x16_f16";
    const WMMA_IU8 = "v_wmma_i32_16x16x16_iu8";

    // -----------------------------------------------------------------------
    // 1. Offline shared HIP doorbell probe -> .hsaco (doorbell_ping.hip)
    // -----------------------------------------------------------------------
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/common/doorbell_ping.hip", "doorbell_ping", isa_audit_step, &.{
        .{
            .name = "hix2_doorbell_ping",
            .max_vgprs = "8",
            .require_insns = &.{ "global_store_dwordx2|global_store_b64", "glc slc" },
        },
    });

    // -----------------------------------------------------------------------
    // 2. Offline minimal HIP-C++ -> .s -> .o -> .hsaco (Phase 0 + 1A + 1B)
    // -----------------------------------------------------------------------
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/common/fwht128_dpp.hip", "fwht128_dpp", isa_audit_step, &.{
        .{
            .name = "hix2_fwht128_f16",
            .max_vgprs = "48",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"ds_write|ds_read"},
        },
        .{
            .name = "hix2_fwht128_scale_f16",
            .max_vgprs = "48",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"ds_write|ds_read"},
        },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/common/common_ops.hip", "common_ops", isa_audit_step, &.{
        .{ .name = "hix2_rms_norm_f32_to_f16", .max_vgprs = "48" },
        .{ .name = "hix2_dense_gemv_f16", .max_vgprs = "48", .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_dense_gemv_f16_m8", .max_vgprs = "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_gemv_f16_multi", .max_vgprs = "48", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_|ds_write|ds_read"} },
        .{ .name = "hix2_batched_dense_multi", .max_vgprs = "96", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_moe_weighted_accum_f32", .max_vgprs = "32" },
        .{ .name = "hix2_moe_weighted_sum_f32", .max_vgprs = "32" },
        .{ .name = "hix2_copy_f32", .max_vgprs = "16" },
        .{ .name = "hix2_copy_bytes_u32", .max_vgprs = "24" },
        .{ .name = "hix2_batch_copy_u32", .max_vgprs = "24" },
        .{ .name = "hix2_softcap_argmax_f32", .max_vgprs = "32" },
        .{ .name = "hix2_softcap_argmax_val_f32", .max_vgprs = "32" },
        .{ .name = "hix2_batched_softcap_argmax", .max_vgprs = "32" },
        .{ .name = "hix2_softcap_argmax_part_f32", .max_vgprs = "32" },
        .{ .name = "hix2_softcap_argmax_final_f32", .max_vgprs = "32" },
        .{ .name = "hix2_sample_logits_f32", .max_vgprs = "64" },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/quant/hi2_gemv.hip", "hi2_gemv", isa_audit_step, &.{
        .{
            .name = "hix2_hi2_gemv_f16",
            .max_vgprs = if (is_rdna3) "96" else "64",
            .require_insns = &.{ "v_perm_b32", DOT2_F16, "global_load_.*slc" },
        },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/quant/hi2_v5.hip", "hi2_v5", isa_audit_step, &.{
        .{
            .name = "hix2_v5_fwht_quant_i8",
            .max_vgprs = "64",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
        },
        .{
            .name = "hix2_v5_fwht_quant_i8_multirow",
            .max_vgprs = "48",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
        },
        .{
            .name = "hix2_v5_unrot_out_128",
            .max_vgprs = "48",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"ds_write|ds_read"},
        },
        .{
            .name = "hix2_v5_gemv_a8",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
            .forbid_insns = &.{"ds_write|ds_read"},
        },
        .{
            .name = "hix2_v5_gemv_a8_splitk",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
            .forbid_insns = &.{"ds_write|ds_read"},
        },
        .{
            .name = "hix2_v5_gemv_a8_cta_sk2",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
        },
        .{
            .name = "hix2_v5_gemv_a8_cta_sk4",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
        },
        .{
            .name = "hix2_v5_gemv_a8_cta_sk4_conv_silu",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
        },
        .{
            .name = "hix2_v5_gemv_a8_grouped",
            .max_vgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
            .forbid_insns = &.{"ds_write|ds_read"},
        },
        .{
            .name = "hix2_v5_gemv_a8_cta_sk2_grouped",
            .max_vgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
        },
        .{
            .name = "hix2_v5_gemv_a8_cta_sk4_grouped",
            .max_vgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
        },
        .{
            .name = "hix2_v5_gemv_a8_cta_sk4_m8",
            .max_vgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
        },
        .{
            .name = "hix2_v5_gemv_a8_cta_sk4_conv_silu_m8",
            .max_vgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
        },
        .{
            .name = "hix2_v5_gemm_a8",
            .max_vgprs = "192",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_"},
        },
        .{
            .name = "hix2_v5_gemm_a8_splitk",
            .max_vgprs = "192",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_"},
        },
        .{
            .name = "hix2_v5_gemm_a8_bm16",
            .max_vgprs = "128",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_"},
        },
        .{
            .name = "hix2_v5_gemm_a8_bm16_splitk",
            .max_vgprs = "128",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_"},
        },
        .{
            .name = "hix2_v5_gemm_a8_bm64",
            .max_vgprs = "208",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_"},
        },
        .{
            .name = "hix2_v5_gemm_a8_bm64_splitk",
            .max_vgprs = "208",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_"},
        },
        .{
            .name = "hix2_v5_splitk_reduce",
            .max_vgprs = "48",
            .forbid_insns = &.{"flat_load_"},
        },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/quant/hi2_v6.hip", "hi2_v6", isa_audit_step, &.{
        .{
            .name = "hix2_v6_gemv_a8",
            .max_vgprs = if (is_rdna3) "128" else "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_cta_sk4",
            .max_vgprs = if (is_rdna3) "128" else "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_smallk",
            .max_vgprs = if (is_rdna3) "128" else "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_m4",
            .max_vgprs = if (is_rdna3) "128" else "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_m6",
            .max_vgprs = if (is_rdna3) "128" else "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_m8",
            .max_vgprs = if (is_rdna3) "128" else "112",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_grouped",
            .max_vgprs = if (is_rdna3) "128" else "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8",
            .max_vgprs = "160",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm16",
            .max_vgprs = "128",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm64",
            .max_vgprs = "208",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm64_bn128",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm64_bn128_plain8",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm32_bn128",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm32_bn128_plain8",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_splitk",
            .max_vgprs = "160",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm16_splitk",
            .max_vgprs = "128",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm64_splitk",
            .max_vgprs = "208",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_splitk_reduce",
            .max_vgprs = "48",
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_mul_row_scale",
            .max_vgprs = "32",
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_mul_row_scale_moe",
            .max_vgprs = "32",
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_unrot_out_128",
            .max_vgprs = "48",
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_unrot_out_128_moe",
            .max_vgprs = "48",
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });

    // Qwen4-35B-A3B Kernel Modules
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/qwen4/qwen4_hc.hip", "qwen4_hc", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_hc_expand_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_norm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_silu_div_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_gate_mix_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_combine_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_combine_norm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_combine_norm_quant_inj_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_silu_inj_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_f16", .max_vgprs = "80", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_inj_f16", .max_vgprs = "48", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_32x64_f16", .max_vgprs = if (is_rdna3) "136" else "112", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_64x64_f16", .max_vgprs = if (is_rdna3) "240" else "200", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_quant_rows_i8", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_64x64_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_64x128_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_64x128_i8_shat8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_silu_inj_64x64_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_silu_inj_64x32_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_silu_inj_64x64_4w_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_silu_inj_32x64_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_silu_inj_64x128_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_splitk_64x64_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_splitk_64x128_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_splitk_64x80_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_splitk_reduce_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_inj_i8", .max_vgprs = "48", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/lfm3/lfm3_block.hip", "lfm3_block", isa_audit_step, &.{
        .{ .name = "hix2_lfm3_embed_gather_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_rmsnorm_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_post_add_rmsnorm_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_add_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_layernorm_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_bias_act_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_swiglu_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_short_conv_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_qk_prep_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_split_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_lfm3_attn_combine_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_tiled_f16", .max_vgprs = "208", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_lfm3_mlp_swiglu_gemm_64x64", .max_vgprs = "256", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_lfm3_decode_mega_b1_f16", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_lfm3_decode_mega_b4_f16", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_lfm3_decode_mega_batch_f16", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/lfm3/lfm3_vision.hip", "lfm3_vision", isa_audit_step, &.{
        .{ .name = "hix2_lfm3_vconv_f16", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_vqk_prep_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_vattn_f16", .max_vgprs = "208", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_lfm3_nv12_to_rgb", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_resize_h", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_resize_v_patchify", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/lfm3/lfm3_audio.hip", "lfm3_audio", isa_audit_step, &.{
        .{ .name = "hix2_lfm3_mel_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_ds_in_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_ds_dw_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_ds_flatten_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_aqk_prep_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_aattn_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_depth_z_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_codebook_sum_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_repeat_rows_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/qwen4/qwen4_ple.hip", "qwen4_ple", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_ple_gate_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_ple_conv_add_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_ple_conv_update_state_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_ple_conv_add_banked_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_ple_kv_proj_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/qwen4/qwen4_gdn.hip", "qwen4_gdn", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_gdn_conv_silu_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_conv_silu_banked_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_conv_silu_2d_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_conv_state_commit_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_step_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_recurrence_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_recurrence_batched_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_recurrence_banked_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_norm_gate_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_norm_gate_fwht_i8", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_rec_norm_gate_fwht_i8", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_rec_norm_gate_fwht_banked_i8", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_chunk_prep_16_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_chunk_prep_32_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_chunk_scan_16_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_chunk_scan_32_f32", .max_vgprs = "80", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/qwen4/qwen4_qsa.hip", "qwen4_qsa", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_qsa_prep_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_prep_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_prep_prefill_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_ring_commit_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_ring_commit_banked_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_topk", .max_vgprs = "64", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_score_gemm", .max_vgprs = "128", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_topk_select", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_split_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_f16", .max_vgprs = if (is_rdna3) "256" else "160", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_split_f16", .max_vgprs = if (is_rdna3) "256" else "160", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_bm16_f16", .max_vgprs = if (is_rdna3) "256" else "160", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_bm16_split_f16", .max_vgprs = if (is_rdna3) "256" else "160", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_bm16_p1_f16", .max_vgprs = if (is_rdna3) "256" else "128", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_bm16_p1_split_f16", .max_vgprs = if (is_rdna3) "256" else "128", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_reduce_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/qwen4/qwen4_qsa_ws.hip", "qwen4_qsa_ws", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_qsa_tail_union_warmup", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_miss_plan", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/qwen4/qwen4_qsa_kvstream.hip", "qwen4_qsa_kvstream", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_qsa_kv_resolve_meta", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_kv_copy_misses", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_kv_stage_copy", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_kv_reset_ring", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/qwen4/qwen4_moe.hip", "qwen4_moe", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_router_topk8_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_router_logits_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_router_select_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_router_select_batch_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_combine_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_combine_ep_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_unrot_combine_ep_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_hc_combine_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_hc_combine_norm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_hc_combine_norm_prefill_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_embed_int8_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_sort_hist", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_sort_scatter", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_sort_tiles_1cta", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_group_small_m", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{
            .name = "hix2_qwen4_moe_unrot_swiglu_fwht_i8",
            .max_vgprs = "64",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_moe_unrot_swiglu_fwht_v6_i8",
            .max_vgprs = "64",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/qwen4/qwen4_mtp.hip", "qwen4_mtp", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_mtp_gemma_rmsnorm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_broadcast_add_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_swiglu_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_moe_gate_up_swiglu_f16", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_moe_down_f16", .max_vgprs = "48", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_dense_w8a16", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_dense_w8a16_prefill", .max_vgprs = "96", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_moe_gate_up_swiglu_w8a16", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_moe_down_w8a16", .max_vgprs = "48", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_q4_lm_argmax_part", .max_vgprs = "64", .require_insns = &.{ DOT4_I8, "v_perm_b32", "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_embed_gemma_norm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_dense_gate_up_swiglu_w8a16", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/qwen4/qwen4_mtp_megakernel.hip", "qwen4_mtp_megakernel", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_mtp_draft_mega", .max_vgprs = "96", .require_insns = &.{ DOT2_F16, DOT4_I8, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_draft_mega_tp", .max_vgprs = "96", .require_insns = &.{ DOT2_F16, DOT4_I8, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/qwen4/dflash2.hip", "dflash2", isa_audit_step, &.{
        .{ .name = "hix2_dflash2_hc_mean_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_embed_rmsnorm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_rmsnorm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_add_rmsnorm_f32_to_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_w8_gemm", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_f16_gemm", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_grouped_conv_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_ctx_kv_prep_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_qk_prep_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_attn_f16", .max_vgprs = "48", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_swiglu_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_topk16_part_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_topk16_final_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_score_edges_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_selector_walk", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/qwen4/qwen4_vision.hip", "qwen4_vision", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_vit_gemm_f16", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_vit_pos_add_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_vit_qkv_rope_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_vit_attn_f16", .max_vgprs = if (is_rdna3) "216" else "160", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_embed_inject_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/qwen4/qwen4_megakernel.hip", "qwen4_megakernel", isa_audit_step, &.{
        .{
            .name = "hix2_qwen4_decode_megakernel",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_decode_megakernel_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_decode_megakernel_v6",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_decode_megakernel_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_decode_megakernel_v6_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_decode_megakernel_v6_tp_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/qwen4/qwen4_verify_megakernel.hip", "qwen4_verify_megakernel", isa_audit_step, &.{
        .{
            .name = "hix2_qwen4_verify_megakernel",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_megakernel_v6",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_megakernel_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_megakernel_v6_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_megakernel_v6_tp_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_attn_slice_v6",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_attn_slice_v6_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_v6",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_v6_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_v6_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_v6_tp_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_v6",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_v6_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_v6_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_v6_tp_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_v6",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_v6_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_v6_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_v6_tp_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/qwen4/qwen4_verify_moe.hip", "qwen4_verify_moe", isa_audit_step, &.{
        .{
            .name = "hix2_qwen4_verify_moe_layer_v6",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_v6_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_v6_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_v6_tp_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/inkling2/inkling2_glue.hip", "inkling2_glue", isa_audit_step, &.{
        .{ .name = "hix2_attn_res_f32", .max_vgprs = "64" },
        .{ .name = "hix2_msg_gate_down_f32", .max_vgprs = "48", .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_msg_gate_mix_f32", .max_vgprs = "48" },
        .{ .name = "hix2_sconv_f32", .max_vgprs = "48" },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/inkling2/inkling2_attn.hip", "inkling2_attn", isa_audit_step, &.{
        .{ .name = "hix2_kv_prep_f16", .max_vgprs = "64" },
        .{ .name = "hix2_rel_attn_decode_f16", .max_vgprs = "64", .require_insns = &.{DOT2_F16} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/inkling2/inkling2_moe_ops.hip", "inkling2_moe_ops", isa_audit_step, &.{
        .{ .name = "hix2_moe_router_topk8_f32", .max_vgprs = "48" },
        .{ .name = "hix2_softcapped_swiglu_f16", .max_vgprs = "32" },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/inkling2/inkling2_paged_attn.hip", "inkling2_paged_attn", isa_audit_step, &.{
        .{ .name = "hix2_kv_prep_paged_f16", .max_vgprs = "64" },
        .{ .name = "hix2_rel_attn_split_paged", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, DOT4_I8 } },
        .{ .name = "hix2_rel_attn_split_reduce", .max_vgprs = "32" },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/inkling2/inkling2_megakernel.hip", "inkling2_megakernel", isa_audit_step, &.{
        .{ .name = "hix2_decode_megakernel", .max_vgprs = "128", .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add", "buffer_load_dwordx4|buffer_load_b128" } },
    });

    // Phase 3 Prefill Modules
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/common/dense_gemm.hip", "dense_gemm", isa_audit_step, &.{
        .{ .name = "hix2_dense_gemm_128x128", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_dense_gemm_64x128", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_dense_gemm_64x64", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_dense_gemm_32x64", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_dense_gemm_64x128_sk", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_dense_gemm_64x64_sk", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_dense_gemm_32x64_sk", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_dense_gemm_sk_reduce", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    // HI4 v0 (W4A4, g32 E4M3 stage-2) uses v_dot8_i32_i4, which only gfx103x
    // exposes. The source still compiles on RDNA3/4 via the scalar fallback in
    // hix2_hi4_codec.h, but the format is never dispatched there.
    if (std.mem.startsWith(u8, gpu_arch, "gfx10")) {
        _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/quant/hi4_gemm.hip", "hi4_gemm", isa_audit_step, &.{
            .{
                .name = "hix2_hi4_gemm",
                .max_vgprs = "128",
                .require_insns = &.{DOT8_I4},
                .forbid_insns = &.{"flat_load_|flat_store_"},
            },
            .{
                .name = "hix2_hi4_gemv",
                .max_vgprs = "128",
                .require_insns = &.{DOT8_I4},
                .forbid_insns = &.{"flat_load_|flat_store_"},
            },
            .{
                .name = "hix2_hi4_gemm_rows",
                .max_vgprs = "128",
                .require_insns = &.{DOT8_I4},
                .forbid_insns = &.{"flat_load_|flat_store_"},
            },
            .{
                .name = "hix2_hi4_gemm_kir",
                .max_vgprs = "128",
                .require_insns = &.{DOT8_I4},
                .forbid_insns = &.{"flat_load_|flat_store_"},
            },
            .{
                .name = "hix2_hi4_esc_rows_gemm",
                .max_vgprs = "128",
                .require_insns = &.{DOT4_I8},
                .forbid_insns = &.{"flat_load_|flat_store_"},
            },
            .{
                .name = "hix2_hi4_prep_esc_sums",
                .max_vgprs = "48",
                .forbid_insns = &.{"flat_load_|flat_store_"},
            },
            .{
                .name = "hix2_hi4_prep_sums",
                .max_vgprs = "48",
                .forbid_insns = &.{"flat_load_|flat_store_"},
            },
            .{
                .name = "hix2_hi4_act_quant",
                .max_vgprs = "96",
                .require_insns = &.{"v_rndne_f32"},
                .forbid_insns = &.{"flat_load_|flat_store_"},
            },
        });
    }

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/quant/hi2_prefill_a8.hip", "hi2_prefill_a8", isa_audit_step, &.{
        .{ .name = "hix2_moe_router_topk8_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_moe_router_logits_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_moe_router_logits_bm64_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_moe_router_select_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_moe_sort_tiles_prefill", .max_vgprs = "64" },
        .{ .name = "hix2_moe_fwht_i8_prefill", .max_vgprs = "64" },
        .{ .name = "hix2_moe_prefill_a8_v8", .max_vgprs = "256", .require_insns = if (is_rdna3) &.{ WMMA_IU8, "v_perm_b32" } else &.{ DOT4_I8, "v_perm_b32" } },
        .{ .name = "hix2_moe_prefill_a8_bm16", .max_vgprs = "128", .require_insns = if (is_rdna3) &.{ WMMA_IU8, "v_perm_b32" } else &.{ DOT4_I8, "v_perm_b32" } },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/quant/hi2_prefill_a16.hip", "hi2_prefill_a16", isa_audit_step, &.{
        .{ .name = "hix2_moe_prefill_a16", .max_vgprs = if (is_rdna3) "256" else "128", .require_insns = if (is_rdna3) &.{ WMMA_F16, "v_perm_b32" } else &.{ DOT2_F16, "v_perm_b32" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/inkling2/inkling2_prefill_attn.hip", "inkling2_prefill_attn", isa_audit_step, &.{
        .{ .name = "hix2_prefill_kv_prep_paged", .max_vgprs = "64" },
        .{ .name = "hix2_prefill_kv_state_commit", .max_vgprs = "32" },
        .{ .name = "hix2_prefill_attn_tiled_fp16", .max_vgprs = if (is_rdna3) "216" else "256", .require_insns = if (is_rdna3) &.{ WMMA_F16, DOT2_F16 } else &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_prefill_attn_tiled_i8", .max_vgprs = if (is_rdna3) "216" else "256", .require_insns = if (is_rdna3) &.{ WMMA_F16, DOT2_F16 } else &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_prefill_attn_l3_split_fp16", .max_vgprs = if (is_rdna3) "216" else "256", .require_insns = if (is_rdna3) &.{ WMMA_F16, DOT2_F16 } else &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_prefill_attn_l3_split_i8", .max_vgprs = if (is_rdna3) "216" else "256", .require_insns = if (is_rdna3) &.{ WMMA_F16, DOT2_F16 } else &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_prefill_attn_l3_combine", .max_vgprs = "48", .require_insns = &.{"global_load_dwordx4|global_load_b128"}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/inkling2/inkling2_prefill_glue.hip", "inkling2_prefill_glue", isa_audit_step, &.{
        .{ .name = "hix2_embed_norm_prefill", .max_vgprs = "32" },
        .{ .name = "hix2_attn_res_prefill", .max_vgprs = "64" },
        .{ .name = "hix2_msg_gate_prep_prefill", .max_vgprs = "32" },
        .{ .name = "hix2_msg_gate_mix_norm_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_msg_gate_mix_gv_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_msg_gate_norm_f16_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_sconv_residual_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_sconv_residual_f32_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_sconv_state_commit_f16", .max_vgprs = "32" },
        .{ .name = "hix2_sconv_state_commit_f32", .max_vgprs = "32" },
        .{ .name = "hix2_moe_accum_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_moe_state_commit", .max_vgprs = "32" },
        .{ .name = "hix2_capture_tap_bf16", .max_vgprs = "16" },
        .{ .name = "hix2_final_norm_tap_prefill", .max_vgprs = "32" },
    });

    // Phase 4 Batched Multi-Sequence Decode Module
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/inkling2/inkling2_batched_decode.hip", "inkling2_batched_decode", isa_audit_step, &.{
        .{ .name = "hix2_batched_kv_prep_paged", .max_vgprs = "64" },
        .{ .name = "hix2_batched_rel_attn_split", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, DOT4_I8 } },
        .{ .name = "hix2_batched_rel_attn_reduce", .max_vgprs = "32" },
        .{ .name = "hix2_batched_sconv_res", .max_vgprs = "48" },
        .{ .name = "hix2_batched_sconv_res_attn_f32", .max_vgprs = "48" },
        .{ .name = "hix2_batched_sconv_res_f32", .max_vgprs = "48" },
        .{ .name = "hix2_batched_moe_group", .max_vgprs = "48" },
        .{ .name = "hix2_batched_moe_fwht_scale", .max_vgprs = "64", .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"} },
        .{ .name = "hix2_batched_hi2_moe", .max_vgprs = "128", .require_insns = &.{ "v_perm_b32", DOT2_F16 } },
        .{ .name = "hix2_batched_moe_accum_sconv_res", .max_vgprs = "48" },
        .{ .name = "hix2_decode_l3_mq4_fp16", .max_vgprs = "96", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_decode_l3_mq4_i8", .max_vgprs = "96", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_decode_l3_mq8_fp16", .max_vgprs = "128", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_decode_l3_mq8_i8", .max_vgprs = "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_"} },
    });

    // Phase 3B DSpark / MTP Speculative Drafter Module
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/inkling2/inkling2_dspark.hip", "inkling2_dspark", isa_audit_step, &.{
        .{ .name = "hix2_dspark_mix_rms", .max_vgprs = if (is_rdna3) "72" else "64" },
        .{ .name = "hix2_dspark_embed_block", .max_vgprs = "64" },
        .{ .name = "hix2_dspark_add_rmsnorm", .max_vgprs = "64" },
        .{ .name = "hix2_dspark_silu_mul", .max_vgprs = "48" },
        .{ .name = "hix2_dspark_linear", .max_vgprs = "96", .require_insns = &.{ DOT2_F16, "global_load_.*slc" } },
        .{ .name = "hix2_dspark_qkv_prep", .max_vgprs = "64" },
        .{ .name = "hix2_dspark_attn_split", .max_vgprs = "128", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_dspark_attn_combine", .max_vgprs = "48" },
        .{ .name = "hix2_dspark_markov_step", .max_vgprs = "64" },
        .{ .name = "hix2_dspark_head_logits", .max_vgprs = "64", .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_dspark_argmax", .max_vgprs = "32" },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/inkling2/inkling2_vit.hip", "inkling2_vit", isa_audit_step, &.{
        .{ .name = "hix2_vit_gather_patches", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_gemm", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_embed", .max_vgprs = "128", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_layernorm", .max_vgprs = "128", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_rope_tables", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_rope_qk", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_pool", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_attention", .max_vgprs = "128", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_inject_embeds", .max_vgprs = "32", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_rgb_to_cells", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_nv12_to_cells", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
    });

    // Phase 4 Push-Only P2P Collective Module
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/common/p2p_allreduce.hip", "p2p_allreduce", isa_audit_step, &.{
        .{ .name = "hix2_p2p_allreduce_f16", .max_vgprs = "80", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_allreduce_ti8_f16", .max_vgprs = "80", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_allreduce_f32", .max_vgprs = "64", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_allgather_f16", .max_vgprs = "64", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_argmax_f32", .max_vgprs = "64", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_zero_u32", .max_vgprs = "16", .forbid_insns = &.{"flat_load_"} },
    });

    // Bootstrap small-BAR GPU blit copy module (embedded in hix2 binary)
    return buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, "kernels/hip/common/blit_copy.hip", "blit_copy", isa_audit_step, &.{
        .{ .name = "hix2_blit_copy", .max_vgprs = "32" },
        .{ .name = "hix2_blit_batch", .max_vgprs = "32" },
    });
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const rocm_path = b.option([]const u8, "rocm-path", "Path to ROCm root for HIP headers") orelse resolveDefaultRocmPath(b);
    const llvm_bin = b.option([]const u8, "llvm-bin", "Path to ROCm LLVM bin dir") orelse resolveDefaultLlvmBin(b, rocm_path);
    const bpf_clang = b.option([]const u8, "bpf-clang", "Host clang binary for eBPF compilation") orelse "/usr/bin/clang";
    const raw_arch = b.option([]const u8, "gpu-arch", "Target AMD GPU arch (auto, both, or comma-separated gfx1030..gfx1036, gfx1100..gfx1103; default: auto)") orelse "auto";
    const gpu_arches = resolveTargetArches(b, raw_arch);
    const multi_arch = gpu_arches.len > 1;

    const options = b.addOptions();
    options.addOption([]const u8, "gpu_arch", gpu_arches[0]);
    options.addOption([]const []const u8, "gpu_arches", gpu_arches);
    const build_options_mod = options.createModule();

    const kir_exe = buildHostKirTool(b);
    const isa_audit_step = b.step("isa-audit", "Run ISA/VGPR/scratch audit gates on compiled .hsaco objects");
    const kir_emit_check = b.addRunArtifact(kir_exe);
    kir_emit_check.addArgs(&.{ "emit", "--check" });
    isa_audit_step.dependOn(&kir_emit_check.step);

    var blit_rdna2: ?std.Build.LazyPath = null;
    var blit_rdna3: ?std.Build.LazyPath = null;
    for (gpu_arches) |arch| {
        const blit = buildAllHipModulesForArch(b, kir_exe, llvm_bin, rocm_path, arch, multi_arch, isa_audit_step);
        if (std.mem.startsWith(u8, arch, "gfx11")) {
            blit_rdna3 = blit;
        } else {
            blit_rdna2 = blit;
        }
    }

    // Phase 4 Non-BTF eBPF Watchdog Object (ebpf/kfd_watch.bpf.c -> zig-out/ebpf/kfd_watch.bpf.o)
    const ebpf_step = b.step("ebpf", "Compile non-BTF eBPF KFD eviction/reclaim watchdog (.bpf.o)");
    const bpf_cc = b.addSystemCommand(&.{
        bpf_clang,
        "-O2",
        "-g",
        "-target",
        "bpf",
        "-D__TARGET_ARCH_x86",
        "-idirafter",
        "/usr/include/x86_64-linux-gnu",
        "-c",
    });
    bpf_cc.addFileArg(b.path("ebpf/kfd_watch.bpf.c"));
    bpf_cc.addArg("-o");
    const bpf_obj = bpf_cc.addOutputFileArg("kfd_watch.bpf.o");
    const install_bpf = b.addInstallFileWithDir(bpf_obj, .{ .custom = "ebpf" }, "kfd_watch.bpf.o");
    ebpf_step.dependOn(&install_bpf.step);
    b.getInstallStep().dependOn(&install_bpf.step);

    // -----------------------------------------------------------------------
    // 3. Shared C ABI module & Zig host executable (zero ROCm libs linked)
    // -----------------------------------------------------------------------
    const translate_abi = b.addTranslateC(.{
        .root_source_file = b.path("abi/hix2_abi.h"),
        .target = target,
        .optimize = optimize,
    });
    const abi_mod = translate_abi.createModule();

    const util_mod = b.createModule(.{
        .root_source_file = b.path("src/util/util.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const codebooks_mod = b.createModule(.{
        .root_source_file = b.path("src/cpu/codebooks.zig"),
        .target = target,
        .optimize = optimize,
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "abi", .module = abi_mod },
            .{ .name = "build_options", .module = build_options_mod },
            .{ .name = "codebooks", .module = codebooks_mod },
            .{ .name = "util", .module = util_mod },
        },
    });

    const empty_blit_wf = b.addWriteFiles();
    const empty_blit = empty_blit_wf.add("empty_blit.hsaco", "");

    exe_mod.addAnonymousImport("blit_copy_rdna2_hsaco", .{ .root_source_file = blit_rdna2 orelse empty_blit });
    exe_mod.addAnonymousImport("blit_copy_rdna3_hsaco", .{ .root_source_file = blit_rdna3 orelse empty_blit });

    const exe = b.addExecutable(.{
        .name = "hix2-smoke",
        .root_module = exe_mod,
    });
    exe.use_llvm = true;

    // -----------------------------------------------------------------------
    // 4. Host unit tests (zig build test) & x86_64 AVX2 / AVX-512 SIMD objects
    // -----------------------------------------------------------------------
    const test_step = b.step("test", "Run host unit tests");
    const main_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "build_options", .module = build_options_mod },
                .{ .name = "codebooks", .module = codebooks_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    main_tests.use_llvm = true;
    main_tests.root_module.addAnonymousImport("blit_copy_rdna2_hsaco", .{ .root_source_file = empty_blit });
    main_tests.root_module.addAnonymousImport("blit_copy_rdna3_hsaco", .{ .root_source_file = empty_blit });

    const cpu_isa_audit_step = b.step("cpu-isa-audit", "Verify x86_64 AVX2/AVX-512 SIMD object and binary ISA separation");
    if (target.result.cpu.arch == .x86_64) {
        const cpu_avx2_target = b.resolveTargetQuery(.{
            .cpu_arch = .x86_64,
            .os_tag = target.result.os.tag,
            .abi = target.result.abi,
            .cpu_model = .{ .explicit = &std.Target.x86.cpu.x86_64_v3 },
        });
        const cpu_avx512_target = b.resolveTargetQuery(.{
            .cpu_arch = .x86_64,
            .os_tag = target.result.os.tag,
            .abi = target.result.abi,
            .cpu_model = .{ .explicit = &std.Target.x86.cpu.skylake_avx512 },
            .cpu_features_add = std.Target.x86.featureSet(&.{.avx512vnni}),
        });
        const codebooks_avx2_mod = b.createModule(.{
            .root_source_file = b.path("src/cpu/codebooks.zig"),
            .target = cpu_avx2_target,
            .optimize = .ReleaseFast,
        });
        const codebooks_avx512_mod = b.createModule(.{
            .root_source_file = b.path("src/cpu/codebooks.zig"),
            .target = cpu_avx512_target,
            .optimize = .ReleaseFast,
        });
        const cpu_avx2_obj = b.addObject(.{
            .name = "cpu_avx2",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/cpu/entry_avx2.zig"),
                .target = cpu_avx2_target,
                .optimize = .ReleaseFast,
                .imports = &.{
                    .{ .name = "codebooks", .module = codebooks_avx2_mod },
                },
            }),
        });
        cpu_avx2_obj.use_llvm = true;
        const cpu_avx512_obj = b.addObject(.{
            .name = "cpu_avx512",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/cpu/entry_avx512.zig"),
                .target = cpu_avx512_target,
                .optimize = .ReleaseFast,
                .imports = &.{
                    .{ .name = "codebooks", .module = codebooks_avx512_mod },
                },
            }),
        });
        cpu_avx512_obj.use_llvm = true;
        exe.root_module.addObject(cpu_avx2_obj);
        exe.root_module.addObject(cpu_avx512_obj);
        main_tests.root_module.addObject(cpu_avx2_obj);
        main_tests.root_module.addObject(cpu_avx512_obj);

        const cpu_audit_cmd = b.addSystemCommand(&.{
            "python3",
            "tools/check_cpu_isa.py",
            "--llvm-objdump",
            b.fmt("{s}/llvm-objdump", .{llvm_bin}),
        });
        cpu_audit_cmd.addArg("--obj-avx2");
        cpu_audit_cmd.addFileArg(cpu_avx2_obj.getEmittedBin());
        cpu_audit_cmd.addArg("--obj-avx512");
        cpu_audit_cmd.addFileArg(cpu_avx512_obj.getEmittedBin());
        cpu_audit_cmd.addArg("--bin");
        cpu_audit_cmd.addFileArg(exe.getEmittedBin());
        cpu_isa_audit_step.dependOn(&cpu_audit_cmd.step);
    }

    b.installArtifact(exe);
    const install_engine = b.addInstallBinFile(exe.getEmittedBin(), "hix2");
    b.getInstallStep().dependOn(&install_engine.step);
    const elf_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/hal/elf_hsaco.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const st_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/safetensors.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const hi2_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/hi2_repack.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "build_options", .module = build_options_mod },
                .{ .name = "codebooks", .module = codebooks_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const hi2_v5_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/hi2_v5.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "build_options", .module = build_options_mod },
                .{ .name = "codebooks", .module = codebooks_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const hi2_v6_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/hi2_v6.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const model_config_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/model_config.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const util_tests = b.addTest(.{
        .root_module = util_mod,
    });
    const qwen4_ngram_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/model/qwen4/ngram.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const kir_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/kir/main.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    kir_tests.use_llvm = true;
    const check_isa_tests = b.addSystemCommand(&.{ "python3", "kernels/test_check_isa.py" });
    test_step.dependOn(&check_isa_tests.step);
    test_step.dependOn(&b.addRunArtifact(kir_tests).step);
    test_step.dependOn(&b.addRunArtifact(main_tests).step);
    test_step.dependOn(&b.addRunArtifact(elf_tests).step);
    test_step.dependOn(&b.addRunArtifact(st_tests).step);
    test_step.dependOn(&b.addRunArtifact(hi2_tests).step);
    test_step.dependOn(&b.addRunArtifact(hi2_v5_tests).step);
    test_step.dependOn(&b.addRunArtifact(hi2_v6_tests).step);
    test_step.dependOn(&b.addRunArtifact(model_config_tests).step);
    test_step.dependOn(&b.addRunArtifact(util_tests).step);
    test_step.dependOn(&b.addRunArtifact(qwen4_ngram_tests).step);
}
