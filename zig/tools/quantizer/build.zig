const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const is_macos = target.result.os.tag == .macos;
    const metal_default = b.option(
        bool,
        "metal",
        "Enable Metal batch Viterbi by default on macOS CLI builds",
    ) orelse is_macos;
    const is_linux = target.result.os.tag == .linux;
    const build_options = b.addOptions();
    build_options.addOption(bool, "metal_available", is_macos);
    build_options.addOption(bool, "metal_default", is_macos and metal_default);
    build_options.addOption(bool, "kfd_available", is_linux);

    const kfd_cli_options = b.addOptions();
    kfd_cli_options.addOption([]const u8, "gpu_arch", "gfx1030");
    kfd_cli_options.addOption([]const []const u8, "gpu_arches", &.{"gfx1030"});
    const kfd_cli_build_options = kfd_cli_options.createModule();
    const empty_blit_cli = b.addWriteFiles().add("empty_kfd_blit.hsaco", "");
    const kfd_hal = if (is_linux) b.createModule(.{
        .root_source_file = b.path("../../src/hal/kfd_aql.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    }) else null;
    if (kfd_hal) |kh| {
        kh.addImport("build_options", kfd_cli_build_options);
        kh.addAnonymousImport("blit_copy_rdna2_hsaco", .{ .root_source_file = empty_blit_cli });
        kh.addAnonymousImport("blit_copy_rdna3_hsaco", .{ .root_source_file = empty_blit_cli });
    }

    const v6 = b.createModule(.{
        .root_source_file = b.path("../../src/loader/hi2_v6.zig"),
        .target = target,
        .optimize = optimize,
    });
    const sfp = b.createModule(.{
        .root_source_file = b.path("../../src/loader/safetensors_portable.zig"),
        .target = target,
        .optimize = optimize,
    });
    const sfw = b.createModule(.{
        .root_source_file = b.path("../../src/loader/safetensors_write.zig"),
        .target = target,
        .optimize = optimize,
    });
    const sf_shards = b.createModule(.{
        .root_source_file = b.path("../../src/loader/safetensors_shards.zig"),
        .target = target,
        .optimize = optimize,
    });
    sf_shards.addImport("safetensors_write", sfw);
    const quant = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/hi2_v62.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    quant.addImport("hi2_v6", v6);
    const v6_profiles = b.createModule(.{
        .root_source_file = b.path("../../src/loader/hi2_v6_profiles.zig"),
        .target = target,
        .optimize = optimize,
    });
    v6_profiles.addImport("hi2_v6", v6);
    const vocab_head_mod = b.createModule(.{
        .root_source_file = b.path("../../src/loader/vocab_head.zig"),
        .target = target,
        .optimize = optimize,
    });
    vocab_head_mod.addImport("hi2_v6", v6);
    const linalg_fwht = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/linalg_fwht.zig"),
        .target = target,
        .optimize = optimize,
    });
    const hess = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/hi2_hessian.zig"),
        .target = target,
        .optimize = optimize,
    });
    hess.addImport("linalg_fwht", linalg_fwht);
    const translate_abi = b.addTranslateC(.{
        .root_source_file = b.path("../../abi/hix2_abi.h"),
        .target = target,
        .optimize = optimize,
    });
    const abi = translate_abi.createModule();
    const util = b.createModule(.{
        .root_source_file = b.path("../../src/util/util.zig"),
        .target = target,
        .optimize = optimize,
    });
    const codebooks = b.createModule(.{
        .root_source_file = b.path("../../src/cpu/codebooks.zig"),
        .target = target,
        .optimize = optimize,
    });
    const hi2_v5 = b.createModule(.{
        .root_source_file = b.path("../../src/loader/hi2_v5.zig"),
        .target = target,
        .optimize = optimize,
    });
    hi2_v5.addImport("abi", abi);
    hi2_v5.addImport("codebooks", codebooks);
    hi2_v5.addImport("util", util);
    const arch_spec = b.createModule(.{
        .root_source_file = b.path("../../src/gpu/arch_spec.zig"),
        .target = target,
        .optimize = optimize,
    });
    const kir_plan = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/kir_plan.zig"),
        .target = target,
        .optimize = optimize,
    });
    kir_plan.addImport("arch_spec", arch_spec);
    kir_plan.addImport("hi2_v6", v6);
    const kir_compute = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/kir_compute.zig"),
        .target = target,
        .optimize = optimize,
    });
    const verify_mod = b.createModule(.{
        .root_source_file = b.path("verify.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos,
    });
    verify_mod.addImport("hi2_v6", v6);
    verify_mod.addImport("vocab_head", vocab_head_mod);
    verify_mod.addImport("safetensors_portable", sfp);
    verify_mod.addImport("safetensors_write", sfw);
    const dequant_mod = b.createModule(.{
        .root_source_file = b.path("dequant.zig"),
        .target = target,
        .optimize = optimize,
    });
    dequant_mod.addImport("hi2_v6", v6);
    dequant_mod.addImport("safetensors_portable", sfp);
    dequant_mod.addImport("safetensors_write", sfw);
    const port_codecs_extra = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/codecs_extra.zig"),
        .target = target,
        .optimize = optimize,
    });
    const port_v5 = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/v5.zig"),
        .target = target,
        .optimize = optimize,
    });
    port_v5.addImport("hi2_v5", hi2_v5);
    port_v5.addImport("kir_compute", kir_compute);
    const port_hi4 = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/hi4.zig"),
        .target = target,
        .optimize = optimize,
    });
    port_hi4.addImport("kir_compute", kir_compute);
    port_hi4.addImport("safetensors_write", sfw);
    port_hi4.addImport("safetensors_shards", sf_shards);
    port_hi4.addImport("hi2_hessian", hess);
    const port_hi4_calib = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/hi4_calib.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_hi4_calib.addImport("kfd_aql", kh);
    port_hi4_calib.addImport("kir_compute", kir_compute);
    port_hi4_calib.addImport("safetensors_write", sfw);
    port_hi4_calib.addImport("safetensors_shards", sf_shards);
    port_hi4_calib.addImport("hi2_hessian", hess);
    const port_hi4_act_qad = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/hi4_act_qad.zig"),
        .target = target,
        .optimize = optimize,
    });
    port_hi4_act_qad.addImport("kir_compute", kir_compute);
    port_hi4_act_qad.addImport("safetensors_write", sfw);
    port_hi4_act_qad.addImport("safetensors_shards", sf_shards);
    const port_qad_engine = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_engine.zig"),
        .target = target,
        .optimize = optimize,
    });
    const port_qad_lfm3_ops = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_lfm3_ops.zig"),
        .target = target,
        .optimize = optimize,
    });
    const port_qad_eval = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_eval.zig"),
        .target = target,
        .optimize = optimize,
    });
    const port_qad_run = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_run.zig"),
        .target = target,
        .optimize = optimize,
    });
    const port_qad_lfm3_model = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_lfm3_model.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const port_qad_v6 = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_v6.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_qad_v6.addImport("kfd_aql", kh);
    port_qad_v6.addImport("hi2_v6", v6);
    port_qad_v6.addImport("kir_compute", kir_compute);
    port_qad_v6.addImport("safetensors_write", sfw);
    port_qad_v6.addImport("safetensors_shards", sf_shards);
    if (is_macos) {
        port_qad_v6.addCSourceFile(.{
            .file = b.path("../../src/quantizer/port/hi4_calib_accel.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        port_qad_v6.linkFramework("Metal", .{ .needed = true });
        port_qad_v6.linkFramework("Foundation", .{ .needed = true });
        port_qad_v6.linkFramework("QuartzCore", .{ .needed = true });
        port_qad_v6.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    }
    const port_qad_dsv41_tensor_map = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_dsv41_tensor_map.zig"),
        .target = target,
        .optimize = optimize,
    });
    const port_qad_dsv41_config = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_dsv41_config.zig"),
        .target = target,
        .optimize = optimize,
    });
    const port_qad_dsv41_layer = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_dsv41_layer.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_qad_dsv41_layer.addImport("kfd_aql", kh);
    port_qad_dsv41_layer.addImport("hi2_v6", v6);
    port_qad_dsv41_layer.addImport("kir_compute", kir_compute);
    port_qad_dsv41_layer.addImport("safetensors_write", sfw);
    port_qad_dsv41_layer.addImport("safetensors_shards", sf_shards);
    const port_qad_dsv41_ops = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_dsv41_ops.zig"),
        .target = target,
        .optimize = optimize,
    });
    const port_mx_source_decode = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/mx_source_decode.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos or is_linux,
    });
    const port_dsv_source = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/dsv_source.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos or is_linux,
    });
    port_dsv_source.addImport("mx_source_decode", port_mx_source_decode);
    const port_qad_dsv41_model = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_dsv41_model.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_qad_dsv41_model.addImport("kfd_aql", kh);
    port_qad_dsv41_model.addImport("hi2_v6", v6);
    port_qad_dsv41_model.addImport("kir_compute", kir_compute);
    port_qad_dsv41_model.addImport("safetensors_write", sfw);
    port_qad_dsv41_model.addImport("safetensors_shards", sf_shards);
    port_qad_dsv41_model.addImport("dsv_source", port_dsv_source);
    const port_mistral5_config = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/mistral5_config.zig"),
        .target = target,
        .optimize = optimize,
    });
    port_mistral5_config.addImport("hi2_v6", v6);
    const port_qad_mistral5_ops = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_mistral5_ops.zig"),
        .target = target,
        .optimize = optimize,
    });
    const configureMistral5TestMod = struct {
        fn apply(
            mod: *std.Build.Module,
            builder: *std.Build,
            kfd_mod: ?*std.Build.Module,
            v6_mod: *std.Build.Module,
            vh_mod: *std.Build.Module,
            kir_mod: *std.Build.Module,
            sfw_mod: *std.Build.Module,
            sfs_mod: *std.Build.Module,
            mx_mod: *std.Build.Module,
            macos: bool,
        ) void {
            if (kfd_mod) |kh| mod.addImport("kfd_aql", kh);
            mod.addImport("hi2_v6", v6_mod);
            mod.addImport("vocab_head", vh_mod);
            mod.addImport("kir_compute", kir_mod);
            mod.addImport("safetensors_write", sfw_mod);
            mod.addImport("safetensors_shards", sfs_mod);
            mod.addImport("mx_source_decode", mx_mod);
            if (macos) {
                mod.addCSourceFile(.{
                    .file = builder.path("../../src/quantizer/port/hi4_calib_accel.m"),
                    .flags = &.{ "-fobjc-arc", "-fblocks" },
                    .language = .objective_c,
                });
                mod.linkFramework("Metal", .{ .needed = true });
                mod.linkFramework("Foundation", .{ .needed = true });
                mod.linkFramework("QuartzCore", .{ .needed = true });
                mod.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
            }
        }
    }.apply;
    const port_qad_mistral5_layer = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_mistral5_layer.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    configureMistral5TestMod(port_qad_mistral5_layer, b, kfd_hal, v6, vocab_head_mod, kir_compute, sfw, sf_shards, port_mx_source_decode, is_macos);
    const port_qad_mistral5_model = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_mistral5_model.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    configureMistral5TestMod(port_qad_mistral5_model, b, kfd_hal, v6, vocab_head_mod, kir_compute, sfw, sf_shards, port_mx_source_decode, is_macos);
    const port_qad_layerwise = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_layerwise.zig"),
        .target = target,
        .optimize = optimize,
    });
    const port_calib = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/calib.zig"),
        .target = target,
        .optimize = optimize,
    });
    const tokenizer_mod = b.createModule(.{
        .root_source_file = b.path("../../src/loader/tokenizer.zig"),
        .target = target,
        .optimize = optimize,
    });
    tokenizer_mod.addImport("util", util);
    const port_qad_mistral5_run = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_mistral5_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    configureMistral5TestMod(port_qad_mistral5_run, b, kfd_hal, v6, vocab_head_mod, kir_compute, sfw, sf_shards, port_mx_source_decode, is_macos);
    port_qad_mistral5_run.addImport("tokenizer", tokenizer_mod);
    const port_qad_dsv41_run = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_dsv41_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_qad_dsv41_run.addImport("kfd_aql", kh);
    port_qad_dsv41_run.addImport("hi2_v6", v6);
    port_qad_dsv41_run.addImport("kir_compute", kir_compute);
    port_qad_dsv41_run.addImport("safetensors_write", sfw);
    port_qad_dsv41_run.addImport("safetensors_shards", sf_shards);
    port_qad_dsv41_run.addImport("dsv_source", port_dsv_source);
    port_qad_dsv41_run.addImport("tokenizer", tokenizer_mod);
    if (is_macos) {
        port_qad_dsv41_run.addCSourceFile(.{
            .file = b.path("../../src/quantizer/port/hi4_calib_accel.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        port_qad_dsv41_run.linkFramework("Metal", .{ .needed = true });
        port_qad_dsv41_run.linkFramework("Foundation", .{ .needed = true });
        port_qad_dsv41_run.linkFramework("QuartzCore", .{ .needed = true });
        port_qad_dsv41_run.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    }
    const lfm3_feed = b.createModule(.{
        .root_source_file = b.path("../../src/model/lfm3/hi4_activation_feed.zig"),
        .target = target,
        .optimize = optimize,
    });
    lfm3_feed.addImport("safetensors_portable", sfp);
    lfm3_feed.addImport("tokenizer", tokenizer_mod);
    const port_moe_transform = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/moe_transform.zig"),
        .target = target,
        .optimize = optimize,
    });
    const port_pipeline = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/pipeline.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_pipeline.addImport("kfd_aql", kh);
    port_pipeline.addImport("kir_compute", kir_compute);
    port_pipeline.addImport("safetensors_write", sfw);
    port_pipeline.addImport("safetensors_shards", sf_shards);
    port_pipeline.addImport("lfm3_activation_feed", lfm3_feed);
    port_pipeline.addImport("dsv_source", port_dsv_source);
    port_pipeline.addImport("mx_source_decode", port_mx_source_decode);
    port_pipeline.addImport("qad_lfm3_model", port_qad_lfm3_model);
    port_pipeline.addImport("qad_run", port_qad_run);
    port_pipeline.addImport("qad_eval", port_qad_eval);
    port_pipeline.addImport("hi2_hessian", hess);
    const port_service = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/service.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_service.addImport("kfd_aql", kh);
    port_service.addImport("kir_compute", kir_compute);
    port_service.addImport("safetensors_write", sfw);
    port_service.addImport("safetensors_shards", sf_shards);
    port_service.addImport("lfm3_activation_feed", lfm3_feed);
    port_service.addImport("dsv_source", port_dsv_source);
    port_service.addImport("mx_source_decode", port_mx_source_decode);
    port_service.addImport("qad_lfm3_model", port_qad_lfm3_model);
    port_service.addImport("qad_run", port_qad_run);
    port_service.addImport("qad_eval", port_qad_eval);
    port_service.addImport("hi2_hessian", hess);
    const port_mod = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/mod.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_mod.addImport("kfd_aql", kh);
    port_mod.addImport("hi2_v5", hi2_v5);
    port_mod.addImport("hi2_v6", v6);
    port_mod.addImport("vocab_head", vocab_head_mod);
    port_mod.addImport("safetensors_write", sfw);
    port_mod.addImport("safetensors_shards", sf_shards);
    port_mod.addImport("lfm3_activation_feed", lfm3_feed);
    port_mod.addImport("dsv_source", port_dsv_source);
    port_mod.addImport("mx_source_decode", port_mx_source_decode);
    port_mod.addImport("qad_lfm3_model", port_qad_lfm3_model);
    port_mod.addImport("qad_run", port_qad_run);
    port_mod.addImport("qad_eval", port_qad_eval);
    port_mod.addImport("tokenizer", tokenizer_mod);
    // The root executable also pulls hi2_v62, which owns
    // src/quantizer/kir_compute.zig through a relative import. Give the
    // aggregate port module an isolated copy so both can share one build.
    const port_kir_src = b.addWriteFiles().addCopyFile(
        b.path("../../src/quantizer/kir_compute.zig"),
        "kir_compute.zig",
    );
    const port_kir = b.createModule(.{
        .root_source_file = port_kir_src,
        .target = target,
        .optimize = optimize,
    });
    port_mod.addImport("kir_compute", port_kir);
    const root = b.createModule(.{
        .root_source_file = b.path("main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos or is_linux,
    });
    if (kfd_hal) |kh| root.addImport("kfd_aql", kh);
    const v7_loader_exe = b.createModule(.{
        .root_source_file = b.path("../../src/loader/hi2_v7.zig"),
        .target = target,
        .optimize = optimize,
    });
    v7_loader_exe.addImport("hi2_v6", v6);
    const v7_quant_exe = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/hi2_v7.zig"),
        .target = target,
        .optimize = optimize,
    });
    v7_quant_exe.addImport("hi2_v6", v6);
    v7_quant_exe.addImport("hi2_v7", v7_loader_exe);
    v7_quant_exe.addImport("hi2_v62", quant);
    v7_quant_exe.addImport("hi2_hessian", hess);
    v7_quant_exe.addImport("linalg_fwht", linalg_fwht);
    port_mod.addImport("hi2_v7", v7_loader_exe);
    port_mod.addImport("hi2_v7_quant", v7_quant_exe);
    port_mod.addImport("hi2_hessian", hess);
    port_hi4.addImport("hi2_v7_quant", v7_quant_exe);
    port_hi4_calib.addImport("hi2_v7_quant", v7_quant_exe);
    port_pipeline.addImport("hi2_v7_quant", v7_quant_exe);
    port_service.addImport("hi2_v7_quant", v7_quant_exe);
    if (is_macos) {
        port_mod.linkFramework("Accelerate", .{ .needed = true });
    }
    const eval_common_mod = b.createModule(.{
        .root_source_file = b.path("eval_common.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos or is_linux,
    });
    eval_common_mod.addImport("hi2_v6", v6);
    eval_common_mod.addImport("hi2_v62", quant);
    eval_common_mod.addImport("hi2_v7", v7_loader_exe);
    eval_common_mod.addImport("hi2_v7_quant", v7_quant_exe);
    eval_common_mod.addImport("hi2_hessian", hess);
    eval_common_mod.addImport("tokenizer", tokenizer_mod);
    if (is_macos) {
        eval_common_mod.linkFramework("Accelerate", .{ .needed = true });
    }
    const eval_v7_mod = b.createModule(.{
        .root_source_file = b.path("eval_v7.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos or is_linux,
    });
    eval_v7_mod.addImport("eval_common", eval_common_mod);
    eval_v7_mod.addImport("hi2_v6", v6);
    eval_v7_mod.addImport("hi2_v62", quant);
    eval_v7_mod.addImport("hi2_v7", v7_loader_exe);
    eval_v7_mod.addImport("hi2_v7_quant", v7_quant_exe);
    eval_v7_mod.addImport("hi2_hessian", hess);
    eval_v7_mod.addImport("safetensors_portable", sfp);
    eval_v7_mod.addImport("tokenizer", tokenizer_mod);
    eval_v7_mod.addImport("port_mod", port_mod);
    if (is_macos) {
        eval_v7_mod.linkFramework("Accelerate", .{ .needed = true });
    }
    const fitq2_quantize_mod = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/fitq2_quantize.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    fitq2_quantize_mod.addImport("linalg_fwht", linalg_fwht);
    if (is_macos) {
        fitq2_quantize_mod.addCSourceFile(.{
            .file = b.path("../../tools/kir-metal/fitq2_metal_host.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        fitq2_quantize_mod.linkFramework("Accelerate", .{ .needed = true });
        fitq2_quantize_mod.linkFramework("Metal", .{ .needed = true });
        fitq2_quantize_mod.linkFramework("Foundation", .{ .needed = true });
        fitq2_quantize_mod.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    }
    const fitq2_hout_mod = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/fitq2_hout.zig"),
        .target = target,
        .optimize = optimize,
    });
    const fitq2_convert_mod = b.createModule(.{
        .root_source_file = b.path("fitq2_convert.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    fitq2_convert_mod.addImport("safetensors_portable", sfp);
    fitq2_convert_mod.addImport("safetensors_write", sfw);
    fitq2_convert_mod.addImport("fitq2_quantize", fitq2_quantize_mod);
    fitq2_convert_mod.addImport("fitq2_hout", fitq2_hout_mod);
    root.addImport("fitq2_convert", fitq2_convert_mod);
    root.addImport("eval_v7", eval_v7_mod);
    const glimmer_eval_mod = b.createModule(.{
        .root_source_file = b.path("glimmer_eval.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos or is_linux,
    });
    glimmer_eval_mod.addImport("hi2_v6", v6);
    glimmer_eval_mod.addImport("hi2_v62", quant);
    glimmer_eval_mod.addImport("hi2_v7", v7_loader_exe);
    glimmer_eval_mod.addImport("hi2_v7_quant", v7_quant_exe);
    glimmer_eval_mod.addImport("hi2_hessian", hess);
    glimmer_eval_mod.addImport("safetensors_portable", sfp);
    glimmer_eval_mod.addImport("tokenizer", tokenizer_mod);
    glimmer_eval_mod.addImport("eval_common", eval_common_mod);
    glimmer_eval_mod.addImport("eval_v7", eval_v7_mod);
    if (is_macos) {
        glimmer_eval_mod.linkFramework("Accelerate", .{ .needed = true });
    }
    root.addImport("glimmer_eval", glimmer_eval_mod);
    const qwen35_eval_mod = b.createModule(.{
        .root_source_file = b.path("qwen35_eval.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos or is_linux,
    });
    qwen35_eval_mod.addImport("hi2_v6", v6);
    qwen35_eval_mod.addImport("hi2_v62", quant);
    qwen35_eval_mod.addImport("hi2_v7", v7_loader_exe);
    qwen35_eval_mod.addImport("hi2_v7_quant", v7_quant_exe);
    qwen35_eval_mod.addImport("tokenizer", tokenizer_mod);
    qwen35_eval_mod.addImport("eval_common", eval_common_mod);
    qwen35_eval_mod.addImport("eval_v7", eval_v7_mod);
    qwen35_eval_mod.addImport("glimmer_eval", glimmer_eval_mod);
    if (is_macos) {
        qwen35_eval_mod.linkFramework("Accelerate", .{ .needed = true });
    }
    root.addImport("qwen35_eval", qwen35_eval_mod);
    const qwen4_eval_mod = b.createModule(.{
        .root_source_file = b.path("qwen4_eval.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos or is_linux,
    });
    qwen4_eval_mod.addImport("hi2_v6", v6);
    qwen4_eval_mod.addImport("hi2_v7", v7_loader_exe);
    qwen4_eval_mod.addImport("safetensors_shards", sf_shards);
    qwen4_eval_mod.addImport("eval_common", eval_common_mod);
    qwen4_eval_mod.addImport("eval_v7", eval_v7_mod);
    qwen4_eval_mod.addImport("port_mod", port_mod);
    if (is_macos) {
        qwen4_eval_mod.linkFramework("Accelerate", .{ .needed = true });
    }
    root.addImport("qwen4_eval", qwen4_eval_mod);
    root.addImport("hi2_v6", v6);
    root.addImport("vocab_head", vocab_head_mod);
    root.addImport("hi2_v6_profiles", v6_profiles);
    root.addImport("hi2_v62", quant);
    root.addImport("hi2_hessian", hess);
    root.addImport("kir_compute", kir_compute);
    root.addImport("kir_plan", kir_plan);
    root.addImport("port_mod", port_mod);
    root.addImport("verify", verify_mod);
    root.addImport("dequant", dequant_mod);
    root.addImport("safetensors_portable", sfp);
    root.addImport("safetensors_write", sfw);
    root.addImport("safetensors_shards", sf_shards);
    root.addImport("lfm3_activation_feed", lfm3_feed);
    root.addImport("dsv_source", port_dsv_source);
    root.addImport("mx_source_decode", port_mx_source_decode);
    root.addImport("build_options", build_options.createModule());
    if (is_macos) {
        root.addCSourceFile(.{
            .file = b.path("../../tools/kir-metal/metal_batch.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        root.addCSourceFile(.{
            .file = b.path("../../tools/kir-metal/metal_hessian_accum.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        root.addCSourceFile(.{
            .file = b.path("../../src/quantizer/port/hi4_calib_accel.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        root.linkFramework("Metal", .{ .needed = true });
        root.linkFramework("Foundation", .{ .needed = true });
        root.linkFramework("QuartzCore", .{ .needed = true });
        root.linkFramework("Accelerate", .{ .needed = true });
        root.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    }
    const exe = b.addExecutable(.{ .name = "hi2-zig", .root_module = root });
    // hi4_calib_accel.zig resolves the Metal host entry points through
    // dlsym(dlopen(null)) so they must not be dead-stripped in release builds.
    exe.link_gc_sections = false;
    b.installArtifact(exe);

    // Scripted stdio MCP handshake: spawn the built binary, send
    // initialize -> tools/list -> hi2_inspect on a tiny generated model, and
    // check the newline-delimited JSON-RPC responses. Exact command:
    //   zig build mcp-smoke
    const toy_header = "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"F16\",\"shape\":[16,128],\"data_offsets\":[0,4096]}}";
    const toy_bytes_len = 8 + toy_header.len + 16 * 128 * 2;
    const toy_bytes = b.allocator.alloc(u8, toy_bytes_len) catch @panic("OOM");
    std.mem.writeInt(u64, toy_bytes[0..8], @intCast(toy_header.len), .little);
    @memcpy(toy_bytes[8 .. 8 + toy_header.len], toy_header);
    @memset(toy_bytes[8 + toy_header.len ..], 0);
    const toy_files = b.addWriteFiles();
    const toy_config = toy_files.add(
        "config.json",
        "{\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3ForCausalLM\"],\"num_hidden_layers\":2,\"hidden_size\":128}",
    );
    _ = toy_files.add("model.safetensors", toy_bytes);
    const mcp_smoke_script =
        \\set -eu
        \\bin="$1"
        \\config="$2"
        \\model_dir=$(cd "$(dirname "$config")" && pwd -P)
        \\test -f "$model_dir/model.safetensors"
        \\tmp=$(mktemp -d)
        \\trap 'rm -rf "$tmp"' EXIT
        \\tmp=$(cd "$tmp" && pwd -P)
        \\mkdir -p "$tmp/out"
        \\inspect=$(printf '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"hi2_inspect","arguments":{"path":"%s"}}}' "$model_dir")
        \\{
        \\  printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2026-07-28","capabilities":{},"clientInfo":{"name":"mcp-smoke","version":"0"}}}'
        \\  printf '%s\n' '{"jsonrpc":"2.0","method":"notifications/initialized"}'
        \\  printf '%s\n' '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'
        \\  printf '%s\n' "$inspect"
        \\  printf '%s\n' '{"jsonrpc":"2.0","id":4,"method":"shutdown"}'
        \\} | "$bin" mcp --model-root "$model_dir" --output-root "$tmp/out" --state-dir "$tmp/state" > "$tmp/responses.jsonl"
        \\test "$(wc -l < "$tmp/responses.jsonl" | tr -d ' ')" -eq 4
        \\grep -q '"id":1' "$tmp/responses.jsonl"
        \\grep -q '"protocolVersion"' "$tmp/responses.jsonl"
        \\tools_line=$(sed -n '2p' "$tmp/responses.jsonl")
        \\test "$(printf '%s' "$tools_line" | grep -o '"name":"hi2_[a-z_]*"' | wc -l | tr -d ' ')" -eq 9
        \\for t in hi2_inspect hi2_plan hi2_quantize hi2_qad hi2_evaluate hi2_status hi2_cancel hi2_validate hi2_portable; do
        \\  printf '%s' "$tools_line" | grep -q "\"name\":\"$t\""
        \\done
        \\inspect_line=$(sed -n '3p' "$tmp/responses.jsonl")
        \\printf '%s' "$inspect_line" | grep -q '"id":3'
        \\printf '%s' "$inspect_line" | grep -q '"isError":false'
        \\printf '%s' "$inspect_line" | grep -q '"resource_id":"model:'
        \\grep -q '"id":4' "$tmp/responses.jsonl"
        \\
    ;
    const mcp_smoke = b.addSystemCommand(&.{ "sh", "-c", mcp_smoke_script, "mcp-smoke" });
    mcp_smoke.addArtifactArg(exe);
    mcp_smoke.addFileArg(toy_config);
    const mcp_smoke_step = b.step(
        "mcp-smoke",
        "Run scripted stdio MCP handshake (initialize -> tools/list -> hi2_inspect on a toy model)",
    );
    mcp_smoke_step.dependOn(&mcp_smoke.step);

    // Keep the pure compute module compiled by the default `zig build` step
    // even though no production kernel imports it yet.
    const kir_compute_check = b.addObject(.{
        .name = "kir_compute_check",
        .root_module = kir_compute,
    });
    b.getInstallStep().dependOn(&kir_compute_check.step);

    const tests = b.addTest(.{ .root_module = root });
    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run quantizer core tests");
    test_step.dependOn(&run_tests.step);

    const kir_compute_tests = b.addTest(.{ .root_module = kir_compute });
    const run_kir_compute_tests = b.addRunArtifact(kir_compute_tests);
    test_step.dependOn(&run_kir_compute_tests.step);

    const hi2_v62_tests = b.addTest(.{ .root_module = quant });
    const run_hi2_v62_tests = b.addRunArtifact(hi2_v62_tests);
    test_step.dependOn(&run_hi2_v62_tests.step);

    const profile_tests = b.addTest(.{ .root_module = v6_profiles });
    const run_profile_tests = b.addRunArtifact(profile_tests);
    test_step.dependOn(&run_profile_tests.step);

    const vocab_head_tests = b.addTest(.{ .root_module = vocab_head_mod });
    const run_vocab_head_tests = b.addRunArtifact(vocab_head_tests);
    test_step.dependOn(&run_vocab_head_tests.step);

    const linalg_fwht_tests = b.addTest(.{ .root_module = linalg_fwht });
    test_step.dependOn(&b.addRunArtifact(linalg_fwht_tests).step);

    const hess_tests = b.addTest(.{ .root_module = hess });
    test_step.dependOn(&b.addRunArtifact(hess_tests).step);

    const fitq2_format = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/fitq2_format.zig"),
        .target = target,
        .optimize = optimize,
    });
    fitq2_format.addImport("linalg_fwht", linalg_fwht);
    const fitq2_format_tests = b.addTest(.{ .root_module = fitq2_format });
    test_step.dependOn(&b.addRunArtifact(fitq2_format_tests).step);

    const fitq2_hessian = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/fitq2_hessian.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    fitq2_hessian.addImport("linalg_fwht", linalg_fwht);
    if (is_macos) {
        fitq2_hessian.linkFramework("Accelerate", .{ .needed = true });
    }
    const fitq2_hessian_tests = b.addTest(.{ .root_module = fitq2_hessian });
    test_step.dependOn(&b.addRunArtifact(fitq2_hessian_tests).step);

    const fitq2_quantize_tests = b.addTest(.{ .root_module = fitq2_quantize_mod });
    test_step.dependOn(&b.addRunArtifact(fitq2_quantize_tests).step);

    const fitq2_hout_tests = b.addTest(.{ .root_module = fitq2_hout_mod });
    test_step.dependOn(&b.addRunArtifact(fitq2_hout_tests).step);

    const fitq2_convert_tests = b.addTest(.{ .root_module = fitq2_convert_mod });
    test_step.dependOn(&b.addRunArtifact(fitq2_convert_tests).step);

    const v7_loader = b.createModule(.{
        .root_source_file = b.path("../../src/loader/hi2_v7.zig"),
        .target = target,
        .optimize = optimize,
    });
    v7_loader.addImport("hi2_v6", v6);
    const v7_loader_tests = b.addTest(.{ .root_module = v7_loader });
    test_step.dependOn(&b.addRunArtifact(v7_loader_tests).step);

    const v7_quant = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/hi2_v7.zig"),
        .target = target,
        .optimize = optimize,
    });
    v7_quant.addImport("hi2_v6", v6);
    v7_quant.addImport("hi2_v7", v7_loader);
    v7_quant.addImport("hi2_v62", quant);
    v7_quant.addImport("hi2_hessian", hess);
    v7_quant.addImport("linalg_fwht", linalg_fwht);
    const v7_quant_tests = b.addTest(.{ .root_module = v7_quant });
    test_step.dependOn(&b.addRunArtifact(v7_quant_tests).step);

    const eval_v7_tests = b.addTest(.{ .root_module = eval_v7_mod });
    test_step.dependOn(&b.addRunArtifact(eval_v7_tests).step);

    const glimmer_eval_tests = b.addTest(.{ .root_module = glimmer_eval_mod });
    test_step.dependOn(&b.addRunArtifact(glimmer_eval_tests).step);

    const qwen35_eval_tests = b.addTest(.{ .root_module = qwen35_eval_mod });
    test_step.dependOn(&b.addRunArtifact(qwen35_eval_tests).step);

    const qwen4_eval_tests = b.addTest(.{ .root_module = qwen4_eval_mod });
    qwen4_eval_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(qwen4_eval_tests).step);

    const calib_manifest_mod = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/calib_manifest.zig"),
        .target = target,
        .optimize = optimize,
    });
    const calib_manifest_tests = b.addTest(.{ .root_module = calib_manifest_mod });
    test_step.dependOn(&b.addRunArtifact(calib_manifest_tests).step);

    const port_qwen4_config = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qwen4_config.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = port_qwen4_config })).step);

    const port_qad_qwen4_ops = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_qwen4_ops.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos,
    });
    if (is_macos) port_qad_qwen4_ops.linkFramework("Accelerate", .{ .needed = true });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = port_qad_qwen4_ops })).step);

    const port_qad_qwen4_layer = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_qwen4_layer.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_qad_qwen4_layer.addImport("kfd_aql", kh);
    port_qad_qwen4_layer.addImport("hi2_v6", v6);
    port_qad_qwen4_layer.addImport("hi2_v7", v7_loader);
    port_qad_qwen4_layer.addImport("hi2_v7_quant", v7_quant);
    port_qad_qwen4_layer.addImport("kir_compute", kir_compute);
    port_qad_qwen4_layer.addImport("safetensors_write", sfw);
    port_qad_qwen4_layer.addImport("safetensors_shards", sf_shards);
    if (is_macos) {
        port_qad_qwen4_layer.addCSourceFile(.{
            .file = b.path("../../src/quantizer/port/hi4_calib_accel.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        port_qad_qwen4_layer.linkFramework("Metal", .{ .needed = true });
        port_qad_qwen4_layer.linkFramework("Foundation", .{ .needed = true });
        port_qad_qwen4_layer.linkFramework("QuartzCore", .{ .needed = true });
        port_qad_qwen4_layer.linkFramework("Accelerate", .{ .needed = true });
        port_qad_qwen4_layer.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    }
    const port_qad_qwen4_layer_tests = b.addTest(.{ .root_module = port_qad_qwen4_layer });
    port_qad_qwen4_layer_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_qwen4_layer_tests).step);

    const port_qad_qwen4_bench = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_qwen4_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_qad_qwen4_bench.addImport("kfd_aql", kh);
    port_qad_qwen4_bench.addImport("hi2_v6", v6);
    port_qad_qwen4_bench.addImport("hi2_v7", v7_loader);
    port_qad_qwen4_bench.addImport("hi2_v7_quant", v7_quant);
    port_qad_qwen4_bench.addImport("kir_compute", kir_compute);
    port_qad_qwen4_bench.addImport("safetensors_write", sfw);
    port_qad_qwen4_bench.addImport("safetensors_shards", sf_shards);
    if (is_macos) {
        port_qad_qwen4_bench.addCSourceFile(.{
            .file = b.path("../../src/quantizer/port/hi4_calib_accel.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        port_qad_qwen4_bench.linkFramework("Metal", .{ .needed = true });
        port_qad_qwen4_bench.linkFramework("Foundation", .{ .needed = true });
        port_qad_qwen4_bench.linkFramework("QuartzCore", .{ .needed = true });
        port_qad_qwen4_bench.linkFramework("Accelerate", .{ .needed = true });
        port_qad_qwen4_bench.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    }
    const bench_qad_exe = b.addExecutable(.{ .name = "qad-qwen4-bench", .root_module = port_qad_qwen4_bench });
    bench_qad_exe.link_gc_sections = false;
    const bench_qad_step = b.step("bench-qad", "Run Qwen4 MoE QAD microbenchmark and profiler");
    bench_qad_step.dependOn(&b.addRunArtifact(bench_qad_exe).step);

    const port_qad_qwen4_model = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_qwen4_model.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_qad_qwen4_model.addImport("kfd_aql", kh);
    port_qad_qwen4_model.addImport("hi2_v6", v6);
    port_qad_qwen4_model.addImport("hi2_v7", v7_loader);
    port_qad_qwen4_model.addImport("hi2_v7_quant", v7_quant);
    port_qad_qwen4_model.addImport("kir_compute", kir_compute);
    port_qad_qwen4_model.addImport("safetensors_write", sfw);
    port_qad_qwen4_model.addImport("safetensors_shards", sf_shards);
    if (is_macos) {
        port_qad_qwen4_model.addCSourceFile(.{
            .file = b.path("../../src/quantizer/port/hi4_calib_accel.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        port_qad_qwen4_model.linkFramework("Metal", .{ .needed = true });
        port_qad_qwen4_model.linkFramework("Foundation", .{ .needed = true });
        port_qad_qwen4_model.linkFramework("QuartzCore", .{ .needed = true });
        port_qad_qwen4_model.linkFramework("Accelerate", .{ .needed = true });
        port_qad_qwen4_model.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    }
    const port_qad_qwen4_model_tests = b.addTest(.{ .root_module = port_qad_qwen4_model });
    port_qad_qwen4_model_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_qwen4_model_tests).step);

    const port_qad_qwen4_engine = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_qwen4_engine.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_qad_qwen4_engine.addImport("kfd_aql", kh);
    port_qad_qwen4_engine.addImport("hi2_v6", v6);
    port_qad_qwen4_engine.addImport("hi2_v7", v7_loader);
    port_qad_qwen4_engine.addImport("hi2_v7_quant", v7_quant);
    port_qad_qwen4_engine.addImport("kir_compute", kir_compute);
    port_qad_qwen4_engine.addImport("safetensors_write", sfw);
    port_qad_qwen4_engine.addImport("safetensors_shards", sf_shards);
    port_qad_qwen4_engine.addImport("tokenizer", tokenizer_mod);
    if (is_macos) {
        port_qad_qwen4_engine.addCSourceFile(.{
            .file = b.path("../../src/quantizer/port/hi4_calib_accel.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        port_qad_qwen4_engine.linkFramework("Metal", .{ .needed = true });
        port_qad_qwen4_engine.linkFramework("Foundation", .{ .needed = true });
        port_qad_qwen4_engine.linkFramework("QuartzCore", .{ .needed = true });
        port_qad_qwen4_engine.linkFramework("Accelerate", .{ .needed = true });
        port_qad_qwen4_engine.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    }
    const port_qad_qwen4_engine_tests = b.addTest(.{ .root_module = port_qad_qwen4_engine });
    port_qad_qwen4_engine_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_qwen4_engine_tests).step);

    const port_qad_qwen4_run = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_qwen4_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_qad_qwen4_run.addImport("kfd_aql", kh);
    port_qad_qwen4_run.addImport("hi2_v6", v6);
    port_qad_qwen4_run.addImport("hi2_v7", v7_loader);
    port_qad_qwen4_run.addImport("hi2_v7_quant", v7_quant);
    port_qad_qwen4_run.addImport("kir_compute", kir_compute);
    port_qad_qwen4_run.addImport("safetensors_write", sfw);
    port_qad_qwen4_run.addImport("safetensors_shards", sf_shards);
    port_qad_qwen4_run.addImport("tokenizer", tokenizer_mod);
    if (is_macos) {
        port_qad_qwen4_run.addCSourceFile(.{
            .file = b.path("../../src/quantizer/port/hi4_calib_accel.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        port_qad_qwen4_run.linkFramework("Metal", .{ .needed = true });
        port_qad_qwen4_run.linkFramework("Foundation", .{ .needed = true });
        port_qad_qwen4_run.linkFramework("QuartzCore", .{ .needed = true });
        port_qad_qwen4_run.linkFramework("Accelerate", .{ .needed = true });
        port_qad_qwen4_run.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    }
    const port_qad_qwen4_run_tests = b.addTest(.{ .root_module = port_qad_qwen4_run });
    port_qad_qwen4_run_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_qwen4_run_tests).step);

    const port_inkling2_config = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/inkling2_config.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = port_inkling2_config })).step);

    const port_qad_inkling2_ops = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_inkling2_ops.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos,
    });
    if (is_macos) port_qad_inkling2_ops.linkFramework("Accelerate", .{ .needed = true });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = port_qad_inkling2_ops })).step);

    const port_qad_inkling2_engine = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_inkling2_engine.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_qad_inkling2_engine.addImport("kfd_aql", kh);
    port_qad_inkling2_engine.addImport("hi2_v6", v6);
    port_qad_inkling2_engine.addImport("hi2_v7", v7_loader);
    port_qad_inkling2_engine.addImport("hi2_v7_quant", v7_quant);
    port_qad_inkling2_engine.addImport("kir_compute", kir_compute);
    port_qad_inkling2_engine.addImport("dsv_source", port_dsv_source);
    port_qad_inkling2_engine.addImport("safetensors_write", sfw);
    port_qad_inkling2_engine.addImport("safetensors_shards", sf_shards);
    port_qad_inkling2_engine.addImport("tokenizer", tokenizer_mod);
    if (is_macos) {
        port_qad_inkling2_engine.addCSourceFile(.{
            .file = b.path("../../src/quantizer/port/hi4_calib_accel.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        port_qad_inkling2_engine.linkFramework("Metal", .{ .needed = true });
        port_qad_inkling2_engine.linkFramework("Foundation", .{ .needed = true });
        port_qad_inkling2_engine.linkFramework("QuartzCore", .{ .needed = true });
        port_qad_inkling2_engine.linkFramework("Accelerate", .{ .needed = true });
        port_qad_inkling2_engine.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    }
    const port_qad_inkling2_engine_tests = b.addTest(.{ .root_module = port_qad_inkling2_engine });
    port_qad_inkling2_engine_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_inkling2_engine_tests).step);

    const port_qad_inkling2_bench = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_inkling2_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_qad_inkling2_bench.addImport("kfd_aql", kh);
    port_qad_inkling2_bench.addImport("hi2_v6", v6);
    port_qad_inkling2_bench.addImport("hi2_v7", v7_loader);
    port_qad_inkling2_bench.addImport("hi2_v7_quant", v7_quant);
    port_qad_inkling2_bench.addImport("kir_compute", kir_compute);
    port_qad_inkling2_bench.addImport("dsv_source", port_dsv_source);
    port_qad_inkling2_bench.addImport("safetensors_write", sfw);
    port_qad_inkling2_bench.addImport("safetensors_shards", sf_shards);
    port_qad_inkling2_bench.addImport("tokenizer", tokenizer_mod);
    if (is_macos) {
        port_qad_inkling2_bench.addCSourceFile(.{
            .file = b.path("../../src/quantizer/port/hi4_calib_accel.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        port_qad_inkling2_bench.linkFramework("Metal", .{ .needed = true });
        port_qad_inkling2_bench.linkFramework("Foundation", .{ .needed = true });
        port_qad_inkling2_bench.linkFramework("QuartzCore", .{ .needed = true });
        port_qad_inkling2_bench.linkFramework("Accelerate", .{ .needed = true });
        port_qad_inkling2_bench.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    }
    const bench_i2_exe = b.addExecutable(.{ .name = "qad-inkling2-bench", .root_module = port_qad_inkling2_bench });
    bench_i2_exe.link_gc_sections = false;
    const bench_i2_step = b.step("bench-qad-inkling2", "Run Inkling-2 MoE QAD microbenchmark");
    bench_i2_step.dependOn(&b.addRunArtifact(bench_i2_exe).step);

    const port_qad_inkling2_run = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_inkling2_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (kfd_hal) |kh| port_qad_inkling2_run.addImport("kfd_aql", kh);
    port_qad_inkling2_run.addImport("hi2_v6", v6);
    port_qad_inkling2_run.addImport("hi2_v7", v7_loader);
    port_qad_inkling2_run.addImport("hi2_v7_quant", v7_quant);
    port_qad_inkling2_run.addImport("kir_compute", kir_compute);
    port_qad_inkling2_run.addImport("dsv_source", port_dsv_source);
    port_qad_inkling2_run.addImport("safetensors_write", sfw);
    port_qad_inkling2_run.addImport("safetensors_shards", sf_shards);
    port_qad_inkling2_run.addImport("tokenizer", tokenizer_mod);
    if (is_macos) {
        port_qad_inkling2_run.addCSourceFile(.{
            .file = b.path("../../src/quantizer/port/hi4_calib_accel.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        port_qad_inkling2_run.linkFramework("Metal", .{ .needed = true });
        port_qad_inkling2_run.linkFramework("Foundation", .{ .needed = true });
        port_qad_inkling2_run.linkFramework("QuartzCore", .{ .needed = true });
        port_qad_inkling2_run.linkFramework("Accelerate", .{ .needed = true });
        port_qad_inkling2_run.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    }
    const port_qad_inkling2_run_tests = b.addTest(.{ .root_module = port_qad_inkling2_run });
    port_qad_inkling2_run_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_inkling2_run_tests).step);

    const port_glimmer_config = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/glimmer_config.zig"),
        .target = target,
        .optimize = optimize,
    });
    port_glimmer_config.addImport("hi2_v7", v7_loader);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = port_glimmer_config })).step);

    const port_qad_glimmer_engine = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_glimmer_engine.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos,
    });
    port_qad_glimmer_engine.addImport("hi2_v6", v6);
    port_qad_glimmer_engine.addImport("hi2_v7", v7_loader);
    port_qad_glimmer_engine.addImport("hi2_v7_quant", v7_quant);
    port_qad_glimmer_engine.addImport("safetensors_write", sfw);
    port_qad_glimmer_engine.addImport("safetensors_shards", sf_shards);
    port_qad_glimmer_engine.addImport("tokenizer", tokenizer_mod);
    if (is_macos) port_qad_glimmer_engine.linkFramework("Accelerate", .{ .needed = true });
    const port_qad_glimmer_engine_tests = b.addTest(.{ .root_module = port_qad_glimmer_engine });
    port_qad_glimmer_engine_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_glimmer_engine_tests).step);

    const port_qad_glimmer_run = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_glimmer_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos,
    });
    port_qad_glimmer_run.addImport("hi2_v6", v6);
    port_qad_glimmer_run.addImport("hi2_v7", v7_loader);
    port_qad_glimmer_run.addImport("hi2_v7_quant", v7_quant);
    port_qad_glimmer_run.addImport("safetensors_write", sfw);
    port_qad_glimmer_run.addImport("safetensors_shards", sf_shards);
    port_qad_glimmer_run.addImport("tokenizer", tokenizer_mod);
    if (is_macos) port_qad_glimmer_run.linkFramework("Accelerate", .{ .needed = true });
    const port_qad_glimmer_run_tests = b.addTest(.{ .root_module = port_qad_glimmer_run });
    port_qad_glimmer_run_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_glimmer_run_tests).step);

    const port_qad_mistral5_v7_engine = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_mistral5_v7_engine.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos,
    });
    port_qad_mistral5_v7_engine.addImport("hi2_v6", v6);
    port_qad_mistral5_v7_engine.addImport("hi2_v7", v7_loader);
    port_qad_mistral5_v7_engine.addImport("hi2_v7_quant", v7_quant);
    port_qad_mistral5_v7_engine.addImport("safetensors_write", sfw);
    port_qad_mistral5_v7_engine.addImport("safetensors_shards", sf_shards);
    port_qad_mistral5_v7_engine.addImport("mx_source_decode", port_mx_source_decode);
    port_qad_mistral5_v7_engine.addImport("tokenizer", tokenizer_mod);
    if (is_macos) port_qad_mistral5_v7_engine.linkFramework("Accelerate", .{ .needed = true });
    const port_qad_mistral5_v7_engine_tests = b.addTest(.{ .root_module = port_qad_mistral5_v7_engine });
    port_qad_mistral5_v7_engine_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_mistral5_v7_engine_tests).step);

    const port_qad_mistral5_v7_run = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_mistral5_v7_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos,
    });
    port_qad_mistral5_v7_run.addImport("hi2_v6", v6);
    port_qad_mistral5_v7_run.addImport("hi2_v7", v7_loader);
    port_qad_mistral5_v7_run.addImport("hi2_v7_quant", v7_quant);
    port_qad_mistral5_v7_run.addImport("safetensors_write", sfw);
    port_qad_mistral5_v7_run.addImport("safetensors_shards", sf_shards);
    port_qad_mistral5_v7_run.addImport("mx_source_decode", port_mx_source_decode);
    port_qad_mistral5_v7_run.addImport("tokenizer", tokenizer_mod);
    if (is_macos) port_qad_mistral5_v7_run.linkFramework("Accelerate", .{ .needed = true });
    const port_qad_mistral5_v7_run_tests = b.addTest(.{ .root_module = port_qad_mistral5_v7_run });
    port_qad_mistral5_v7_run_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_mistral5_v7_run_tests).step);

    const shard_test_mod = b.createModule(.{
        .root_source_file = b.path("shard_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    shard_test_mod.addImport("safetensors_shards", sf_shards);
    const shard_tests = b.addTest(.{ .root_module = shard_test_mod });
    const run_shard_tests = b.addRunArtifact(shard_tests);
    test_step.dependOn(&run_shard_tests.step);
    const sf_shards_tests = b.addTest(.{ .root_module = sf_shards });
    test_step.dependOn(&b.addRunArtifact(sf_shards_tests).step);

    const port_codecs_extra_tests = b.addTest(.{ .root_module = port_codecs_extra });
    test_step.dependOn(&b.addRunArtifact(port_codecs_extra_tests).step);
    const port_qad_v6_tests = b.addTest(.{ .root_module = port_qad_v6 });
    port_qad_v6_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_v6_tests).step);
    const port_qad_dsv41_tensor_map_tests = b.addTest(.{ .root_module = port_qad_dsv41_tensor_map });
    test_step.dependOn(&b.addRunArtifact(port_qad_dsv41_tensor_map_tests).step);
    const port_qad_dsv41_config_tests = b.addTest(.{ .root_module = port_qad_dsv41_config });
    test_step.dependOn(&b.addRunArtifact(port_qad_dsv41_config_tests).step);
    const port_qad_dsv41_layer_tests = b.addTest(.{ .root_module = port_qad_dsv41_layer });
    test_step.dependOn(&b.addRunArtifact(port_qad_dsv41_layer_tests).step);
    const port_qad_ops_common = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_ops_common.zig"),
        .target = target,
        .optimize = optimize,
    });
    const port_qad_ops_common_tests = b.addTest(.{ .root_module = port_qad_ops_common });
    test_step.dependOn(&b.addRunArtifact(port_qad_ops_common_tests).step);

    const port_qad_dsv41_ops_tests = b.addTest(.{ .root_module = port_qad_dsv41_ops });
    test_step.dependOn(&b.addRunArtifact(port_qad_dsv41_ops_tests).step);
    const port_qad_dsv41_model_tests = b.addTest(.{ .root_module = port_qad_dsv41_model });
    test_step.dependOn(&b.addRunArtifact(port_qad_dsv41_model_tests).step);
    const port_qad_dsv41_run_tests = b.addTest(.{ .root_module = port_qad_dsv41_run });
    port_qad_dsv41_run_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_dsv41_run_tests).step);
    const port_mistral5_config_tests = b.addTest(.{ .root_module = port_mistral5_config });
    test_step.dependOn(&b.addRunArtifact(port_mistral5_config_tests).step);
    const port_qad_mistral5_ops_tests = b.addTest(.{ .root_module = port_qad_mistral5_ops });
    test_step.dependOn(&b.addRunArtifact(port_qad_mistral5_ops_tests).step);
    const port_qad_mistral5_layer_tests = b.addTest(.{ .root_module = port_qad_mistral5_layer });
    port_qad_mistral5_layer_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_mistral5_layer_tests).step);
    const port_qad_mistral5_model_tests = b.addTest(.{ .root_module = port_qad_mistral5_model });
    port_qad_mistral5_model_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_mistral5_model_tests).step);
    const port_qad_mistral5_run_tests = b.addTest(.{ .root_module = port_qad_mistral5_run });
    port_qad_mistral5_run_tests.link_gc_sections = false;
    test_step.dependOn(&b.addRunArtifact(port_qad_mistral5_run_tests).step);
    const port_qad_layerwise_tests = b.addTest(.{ .root_module = port_qad_layerwise });
    test_step.dependOn(&b.addRunArtifact(port_qad_layerwise_tests).step);
    const port_qad_engine_tests = b.addTest(.{ .root_module = port_qad_engine });
    test_step.dependOn(&b.addRunArtifact(port_qad_engine_tests).step);
    const port_qad_lfm3_ops_tests = b.addTest(.{ .root_module = port_qad_lfm3_ops });
    test_step.dependOn(&b.addRunArtifact(port_qad_lfm3_ops_tests).step);
    const port_qad_eval_tests = b.addTest(.{ .root_module = port_qad_eval });
    test_step.dependOn(&b.addRunArtifact(port_qad_eval_tests).step);
    const port_qad_run_tests = b.addTest(.{ .root_module = port_qad_run });
    test_step.dependOn(&b.addRunArtifact(port_qad_run_tests).step);
    const port_qad_lfm3_model_tests = b.addTest(.{ .root_module = port_qad_lfm3_model });
    test_step.dependOn(&b.addRunArtifact(port_qad_lfm3_model_tests).step);
    const port_calib_tests = b.addTest(.{ .root_module = port_calib });
    test_step.dependOn(&b.addRunArtifact(port_calib_tests).step);
    const lfm3_feed_tests = b.addTest(.{ .root_module = lfm3_feed });
    test_step.dependOn(&b.addRunArtifact(lfm3_feed_tests).step);
    const port_moe_transform_tests = b.addTest(.{ .root_module = port_moe_transform });
    test_step.dependOn(&b.addRunArtifact(port_moe_transform_tests).step);
    const port_mx_source_decode_tests = b.addTest(.{ .root_module = port_mx_source_decode });
    test_step.dependOn(&b.addRunArtifact(port_mx_source_decode_tests).step);
    const port_dsv_source_tests = b.addTest(.{ .root_module = port_dsv_source });
    test_step.dependOn(&b.addRunArtifact(port_dsv_source_tests).step);
    const port_pipeline_tests = b.addTest(.{ .root_module = port_pipeline });
    test_step.dependOn(&b.addRunArtifact(port_pipeline_tests).step);
    const port_service_tests = b.addTest(.{ .root_module = port_service });
    test_step.dependOn(&b.addRunArtifact(port_service_tests).step);
    test_step.dependOn(&mcp_smoke.step);
    const port_v5_tests = b.addTest(.{ .root_module = port_v5 });
    test_step.dependOn(&b.addRunArtifact(port_v5_tests).step);
    const port_hi4_tests = b.addTest(.{ .root_module = port_hi4 });
    test_step.dependOn(&b.addRunArtifact(port_hi4_tests).step);
    const port_hi4_calib_tests = b.addTest(.{ .root_module = port_hi4_calib });
    test_step.dependOn(&b.addRunArtifact(port_hi4_calib_tests).step);
    const port_hi4_act_qad_tests = b.addTest(.{ .root_module = port_hi4_act_qad });
    test_step.dependOn(&b.addRunArtifact(port_hi4_act_qad_tests).step);
    const port_mod_tests = b.addTest(.{ .root_module = port_mod });
    test_step.dependOn(&b.addRunArtifact(port_mod_tests).step);

    const verify_tests = b.addTest(.{ .root_module = verify_mod });
    const run_verify_tests = b.addRunArtifact(verify_tests);
    test_step.dependOn(&run_verify_tests.step);

    if (is_linux) {
        const kh = kfd_hal.?;

        const kfd_backend_mod = b.createModule(.{
            .root_source_file = b.path("kfd_backend.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        kfd_backend_mod.addImport("kfd_aql", kh);

        const kfd_encoder_mod = b.createModule(.{
            .root_source_file = b.path("kfd_encoder.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        kfd_encoder_mod.addImport("kfd_backend", kfd_backend_mod);
        kfd_encoder_mod.addImport("hi2_v62", quant);
        kfd_encoder_mod.addImport("kir_plan", kir_plan);
        root.addImport("kfd_encoder", kfd_encoder_mod);

        const kfd_tests = b.addTest(.{ .root_module = kfd_backend_mod });
        const run_kfd = b.addRunArtifact(kfd_tests);
        const kfd_step = b.step("kfd-test", "Compile KFD/AQL rocmless backend (Linux target)");
        kfd_step.dependOn(&run_kfd.step);
    }
}
