//! Native Zig 0.17.1 host CLI for HIX2-KIR:
//!   kir emit [--check] [--root <dir>] [--hip-dir <dir>] [--common-dir <dir>] [--quant-dir <dir>] [--zig-dir <dir>]
//!   kir check-isa --hsaco <path> --kernel <name> --max-vgprs <n> [options]
//!   kir verify-isa (--asm <path> | --hsaco <path>) [--kernel <name>] [--mcpu <arch>] [--check-p2p] [--json]
//!   kir pareto [--arch <arch>] [--op dense_gemm|hi2_v5|hi2_v6|hi4] [--m <n>] [--n <n>] [--k <n>] [--num-cus <n>] [--top-k <n>] [--json]

const std = @import("std");
pub const targets = @import("targets.zig");
pub const planner = @import("planner.zig");
pub const emit = @import("emit.zig");
pub const verify_isa = @import("verify_isa.zig");

fn writeJsonStr(w: anytype, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => {
                if (c < 0x20) {
                    try w.print("\\u{x:0>4}", .{c});
                } else {
                    try w.writeByte(c);
                }
            },
        }
    }
    try w.writeByte('"');
}

fn printUsage(w: anytype) !void {
    try w.writeAll(
        \\Usage: kir <subcommand> [options]
        \\
        \\Subcommands:
        \\  emit        Emit or --check generated KIR artifacts (arch specs, dense/quant wrapper .hip files)
        \\  check-isa   Audit .hsaco ELF64 metadata, .kd VGPRs, occupancy cliffs, and required/forbidden ISA patterns
        \\  verify-isa  Run Tier-1 static AMDGCN CFG / divergent barrier / LDS / P2P happens-before verifier
        \\  pareto      Solve and rank Pareto-optimal dense_gemm or quant-family schedules for a target RDNA architecture
        \\
    );
}

fn nextArgVal(it: *std.process.Args.Iterator, flag: []const u8, err_w: anytype) ![]const u8 {
    return it.next() orelse {
        try err_w.print("Missing value for {s}\n", .{flag});
        return error.InvalidArgs;
    };
}

fn cmdEmit(
    allocator: std.mem.Allocator,
    io: std.Io,
    it: *std.process.Args.Iterator,
    out: anytype,
    err_w: anytype,
) !u8 {
    var check_only = false;
    var root: []const u8 = ".";
    var hip_dir: ?[]const u8 = null;
    var common_dir: ?[]const u8 = null;
    var quant_dir: ?[]const u8 = null;
    var zig_dir: ?[]const u8 = null;

    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--check")) {
            check_only = true;
        } else if (std.mem.eql(u8, arg, "--root")) {
            root = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--hip-dir")) {
            hip_dir = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--common-dir")) {
            common_dir = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--quant-dir")) {
            quant_dir = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--zig-dir")) {
            zig_dir = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try out.writeAll("Usage: kir emit [--check] [--root <dir>] [--hip-dir <dir>] [--common-dir <dir>] [--quant-dir <dir>] [--zig-dir <dir>]\n");
            return 0;
        } else {
            try err_w.print("Unknown emit flag: {s}\n", .{arg});
            return 2;
        }
    }

    const drifts = try emit.writeOrCheck(allocator, io, .{
        .root = root,
        .check_only = check_only,
        .hip_dir = hip_dir,
        .common_dir = common_dir,
        .quant_dir = quant_dir,
        .zig_dir = zig_dir,
    });
    defer {
        for (drifts) |d| allocator.free(d);
        allocator.free(drifts);
    }

    if (check_only and drifts.len > 0) {
        try out.writeAll("DRIFT DETECTED: ");
        for (drifts, 0..) |d, idx| {
            if (idx > 0) try out.writeAll(", ");
            try out.writeAll(d);
        }
        try out.writeByte('\n');
        return 1;
    }

    if (check_only) {
        try out.writeAll("OK\n");
    } else {
        try out.writeAll("Generated KIR artifacts successfully\n");
    }
    return 0;
}

fn writeAuditReportJson(w: anytype, rep: verify_isa.AuditReport) !void {
    try w.writeAll("{\"kernel\":");
    try writeJsonStr(w, rep.kernel);
    try w.writeAll(",\"mcpu\":");
    try writeJsonStr(w, rep.mcpu);
    try w.print(
        ",\"vgpr\":{d},\"kd_vgpr\":{d},\"sgpr\":{d},\"lds_bytes\":{d},\"scratch_bytes\":{d},\"vgpr_spill\":{d},\"sgpr_spill\":{d},\"vgpr_waves_per_simd\":{d}",
        .{ rep.vgpr, rep.kd_vgpr, rep.sgpr, rep.lds_bytes, rep.scratch_bytes, rep.vgpr_spill, rep.sgpr_spill, rep.vgpr_waves_per_simd },
    );
    if (rep.lds_waves_per_simd) |lw| {
        try w.print(",\"lds_waves_per_simd\":{d}", .{lw});
    } else {
        try w.writeAll(",\"lds_waves_per_simd\":null");
    }
    try w.print(",\"effective_waves_per_simd\":{d},\"vgpr_headroom_to_cliff\":{d}", .{ rep.effective_waves_per_simd, rep.vgpr_headroom_to_cliff });
    if (rep.expected_waves_per_simd) |ew| {
        try w.print(",\"expected_waves_per_simd\":{d}", .{ew});
    } else {
        try w.writeAll(",\"expected_waves_per_simd\":null");
    }
    if (rep.occupancy_delta) |od| {
        try w.print(",\"occupancy_delta\":{d}", .{od});
    } else {
        try w.writeAll(",\"occupancy_delta\":null");
    }
    try w.print(",\"passed\":{s},\"errors\":[", .{if (rep.passed) "true" else "false"});
    for (rep.errors, 0..) |e, idx| {
        if (idx > 0) try w.writeByte(',');
        try writeJsonStr(w, e);
    }
    try w.writeAll("]}\n");
}

fn cmdCheckIsa(
    allocator: std.mem.Allocator,
    io: std.Io,
    it: *std.process.Args.Iterator,
    out: anytype,
    err_w: anytype,
) !u8 {
    var llvm_bin_opt: ?[]const u8 = null;
    var mcpu: []const u8 = "gfx1030";
    var hsaco_path_opt: ?[]const u8 = null;
    var kernel_opt: ?[]const u8 = null;
    var max_vgprs_opt: ?u32 = null;
    var threads_per_wg: ?u32 = null;
    var min_waves: ?u32 = null;
    var expected_waves: ?u32 = null;
    var max_occ_delta: ?i32 = null;
    var json_mode = false;

    var require_insns: std.ArrayList([]const u8) = .empty;
    defer require_insns.deinit(allocator);
    var forbid_insns: std.ArrayList([]const u8) = .empty;
    defer forbid_insns.deinit(allocator);

    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--llvm-bin")) {
            llvm_bin_opt = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--mcpu")) {
            mcpu = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--hsaco")) {
            hsaco_path_opt = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--kernel")) {
            kernel_opt = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--max-vgprs")) {
            const v = try nextArgVal(it, arg, err_w);
            max_vgprs_opt = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--require-insn")) {
            try require_insns.append(allocator, try nextArgVal(it, arg, err_w));
        } else if (std.mem.eql(u8, arg, "--forbid-insn")) {
            try forbid_insns.append(allocator, try nextArgVal(it, arg, err_w));
        } else if (std.mem.eql(u8, arg, "--threads-per-wg")) {
            const v = try nextArgVal(it, arg, err_w);
            threads_per_wg = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--min-waves-per-simd")) {
            const v = try nextArgVal(it, arg, err_w);
            min_waves = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--expected-waves-per-simd")) {
            const v = try nextArgVal(it, arg, err_w);
            expected_waves = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--max-occupancy-delta")) {
            const v = try nextArgVal(it, arg, err_w);
            max_occ_delta = std.fmt.parseInt(i32, v, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_mode = true;
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try out.writeAll("Usage: kir check-isa --hsaco <path> --kernel <name> --max-vgprs <n> [--mcpu <arch>] [--llvm-bin <dir>] [--require-insn <pat>] [--forbid-insn <pat>] [--threads-per-wg <n>] [--min-waves-per-simd <n>] [--expected-waves-per-simd <n>] [--max-occupancy-delta <n>] [--json]\n");
            return 0;
        } else {
            try err_w.print("Unknown check-isa flag: {s}\n", .{arg});
            return 2;
        }
    }

    const hsaco_path = hsaco_path_opt orelse {
        try err_w.writeAll("check-isa: --hsaco is required\n");
        return 2;
    };
    const kernel_name = kernel_opt orelse {
        try err_w.writeAll("check-isa: --kernel is required\n");
        return 2;
    };
    const max_vgprs = max_vgprs_opt orelse {
        try err_w.writeAll("check-isa: --max-vgprs is required\n");
        return 2;
    };

    const llvm_bin = if (llvm_bin_opt) |lb|
        try allocator.dupe(u8, lb)
    else
        try verify_isa.defaultLlvmBin(allocator, io);
    defer allocator.free(llvm_bin);

    const elf_bytes = try std.Io.Dir.cwd().readFileAlloc(io, hsaco_path, allocator, .limited(64 * 1024 * 1024));
    defer allocator.free(elf_bytes);

    const meta = try verify_isa.parseElfKernelMetadata(allocator, elf_bytes, kernel_name);
    const wave_sz: u32 = if (meta.wavefront_size == 32 or meta.wavefront_size == 64) meta.wavefront_size else 32;
    const kd_vgprs = try verify_isa.readKdAllocatedVgprs(elf_bytes, kernel_name, wave_sz);

    const disasm = try verify_isa.runLlvmObjdump(allocator, io, llvm_bin, mcpu, hsaco_path);
    defer allocator.free(disasm);
    const k_dis = verify_isa.extractKernelDisasm(disasm, kernel_name);

    var report = try verify_isa.buildAuditReport(allocator, .{
        .kernel_name = kernel_name,
        .mcpu = mcpu,
        .meta = meta,
        .kd_vgprs = kd_vgprs,
        .max_vgprs = max_vgprs,
        .k_dis = k_dis,
        .require_insns = require_insns.items,
        .forbid_insns = forbid_insns.items,
        .threads_per_wg = threads_per_wg,
        .min_waves_per_simd = min_waves,
        .expected_waves_per_simd = expected_waves,
        .max_occupancy_delta = max_occ_delta,
    });
    defer report.deinit(allocator);

    if (json_mode) {
        try writeAuditReportJson(out, report);
        return if (report.passed) 0 else 1;
    }

    if (!report.passed) {
        for (report.errors) |e| {
            try err_w.print("[ISA-AUDIT FAIL] {s}\n", .{e});
        }
        return 1;
    }

    try out.print(
        "[ISA-AUDIT PASS] {s}: wave={d} vgpr={d}/{d} (kd={d}, {d}w/simd) sgpr={d} spill={d}v/{d}s lds={d}B scratch={d}B\n",
        .{
            kernel_name,
            meta.wavefront_size,
            meta.vgpr_count,
            max_vgprs,
            kd_vgprs,
            report.effective_waves_per_simd,
            meta.sgpr_count,
            meta.vgpr_spill_count,
            meta.sgpr_spill_count,
            meta.group_segment_fixed_size,
            meta.private_segment_fixed_size,
        },
    );
    return 0;
}

fn writeVerifyReportJson(w: anytype, rep: verify_isa.VerifyReport) !void {
    try w.writeAll("{\"schema_version\":");
    try writeJsonStr(w, rep.schema_version);
    try w.writeAll(",\"mcpu\":");
    try writeJsonStr(w, rep.mcpu);
    try w.writeAll(",\"source\":");
    try writeJsonStr(w, rep.source);
    try w.print(",\"passed\":{s},\"kernels\":[", .{if (rep.passed) "true" else "false"});
    for (rep.kernels, 0..) |k, ki| {
        if (ki > 0) try w.writeByte(',');
        try w.writeAll("{\"kernel\":");
        try writeJsonStr(w, k.kernel);
        try w.writeAll(",\"mcpu\":");
        try writeJsonStr(w, k.mcpu);
        try w.print(
            ",\"passed\":{s},\"p2p_checked\":{s},\"p2p_auto_triggered\":{s},\"stats\":{{\"blocks\":{d},\"edges\":{d},\"back_edges\":{d},\"instructions\":{d},\"max_exec_depth\":{d},\"barriers\":{d},\"ds_writes\":{d},\"ds_reads\":{d},\"ds_shuffles\":{d},\"global_atomics\":{d},\"sleeps\":{d}}},\"diagnostics\":[",
            .{
                if (k.passed) "true" else "false",
                if (k.p2p_checked) "true" else "false",
                if (k.p2p_auto_triggered) "true" else "false",
                k.stats.blocks,
                k.stats.edges,
                k.stats.back_edges,
                k.stats.instructions,
                k.stats.max_exec_depth,
                k.stats.barriers,
                k.stats.ds_writes,
                k.stats.ds_reads,
                k.stats.ds_shuffles,
                k.stats.global_atomics,
                k.stats.sleeps,
            },
        );
        for (k.diagnostics, 0..) |d, di| {
            if (di > 0) try w.writeByte(',');
            try w.writeAll("{\"severity\":");
            try writeJsonStr(w, d.severity);
            try w.writeAll(",\"rule\":");
            try writeJsonStr(w, d.rule);
            try w.writeAll(",\"kernel\":");
            try writeJsonStr(w, d.kernel);
            try w.writeAll(",\"block\":");
            try writeJsonStr(w, d.block);
            try w.print(",\"line\":{d},\"instruction\":", .{d.line});
            try writeJsonStr(w, d.instruction);
            try w.writeAll(",\"message\":");
            try writeJsonStr(w, d.message);
            try w.writeByte('}');
        }
        try w.writeAll("],\"errors\":[");
        for (k.errors, 0..) |e, ei| {
            if (ei > 0) try w.writeByte(',');
            try writeJsonStr(w, e);
        }
        try w.writeAll("]}");
    }
    try w.writeAll("],\"errors\":[");
    for (rep.errors, 0..) |e, ei| {
        if (ei > 0) try w.writeByte(',');
        try writeJsonStr(w, e);
    }
    try w.writeAll("]}\n");
}

fn cmdVerifyIsa(
    allocator: std.mem.Allocator,
    io: std.Io,
    it: *std.process.Args.Iterator,
    out: anytype,
    err_w: anytype,
) !u8 {
    var asm_path: ?[]const u8 = null;
    var hsaco_path: ?[]const u8 = null;
    var kernel_opt: ?[]const u8 = null;
    var mcpu: []const u8 = "gfx1030";
    var llvm_bin_opt: ?[]const u8 = null;
    var check_p2p = false;
    var json_mode = false;

    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--asm")) {
            asm_path = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--hsaco")) {
            hsaco_path = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--kernel")) {
            kernel_opt = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--mcpu")) {
            mcpu = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--llvm-bin")) {
            llvm_bin_opt = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--check-p2p")) {
            check_p2p = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_mode = true;
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try out.writeAll("Usage: kir verify-isa (--asm <path> | --hsaco <path>) [--kernel <name>] [--mcpu <arch>] [--llvm-bin <dir>] [--check-p2p] [--json]\n");
            return 0;
        } else {
            try err_w.print("Unknown verify-isa flag: {s}\n", .{arg});
            return 2;
        }
    }

    if ((asm_path == null) == (hsaco_path == null)) {
        try err_w.writeAll("verify-isa: pass exactly one of --asm or --hsaco\n");
        return 2;
    }

    var text: []u8 = undefined;
    var is_objdump = false;
    var src_label: []const u8 = undefined;
    if (asm_path) |ap| {
        text = try std.Io.Dir.cwd().readFileAlloc(io, ap, allocator, .limited(64 * 1024 * 1024));
        src_label = ap;
    } else {
        const hp = hsaco_path.?;
        const llvm_bin = if (llvm_bin_opt) |lb|
            try allocator.dupe(u8, lb)
        else
            try verify_isa.defaultLlvmBin(allocator, io);
        defer allocator.free(llvm_bin);
        text = try verify_isa.runLlvmObjdump(allocator, io, llvm_bin, mcpu, hp);
        is_objdump = true;
        src_label = hp;
    }
    defer allocator.free(text);

    var report = try verify_isa.verifyAsmText(allocator, text, .{
        .kernel = kernel_opt,
        .mcpu = mcpu,
        .check_p2p = check_p2p,
        .is_objdump = is_objdump,
        .source = src_label,
    });
    defer report.deinit();

    if (json_mode) {
        try writeVerifyReportJson(out, report);
    } else {
        for (report.kernels) |k| {
            const tag = if (k.passed) "PASS" else "FAIL";
            const p2p_tag = if (k.p2p_checked) " p2p=on" else "";
            try out.print(
                "[ISA-VERIFY {s}] {s} ({s}): bb={d} edges={d} back={d} insns={d} max_exec_depth={d} barriers={d} ds_w={d} ds_r={d} shuf={d}{s}\n",
                .{
                    tag,
                    k.kernel,
                    k.mcpu,
                    k.stats.blocks,
                    k.stats.edges,
                    k.stats.back_edges,
                    k.stats.instructions,
                    k.stats.max_exec_depth,
                    k.stats.barriers,
                    k.stats.ds_writes,
                    k.stats.ds_reads,
                    k.stats.ds_shuffles,
                    p2p_tag,
                },
            );
        }
        for (report.errors) |e| {
            try out.print("  {s}\n", .{e});
        }
    }
    return if (report.passed) 0 else 1;
}

fn cmdPareto(
    allocator: std.mem.Allocator,
    it: *std.process.Args.Iterator,
    out: anytype,
    err_w: anytype,
) !u8 {
    var arch_str: []const u8 = "gfx1030";
    var op_str: []const u8 = "dense_gemm";
    var m: u32 = 64;
    var n: u32 = 4096;
    var k: u32 = 4096;
    var num_cus: ?u32 = null;
    var top_k: usize = 6;
    var json_mode = false;

    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--arch")) {
            arch_str = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--op")) {
            op_str = try nextArgVal(it, arg, err_w);
        } else if (std.mem.eql(u8, arg, "--m")) {
            m = std.fmt.parseInt(u32, try nextArgVal(it, arg, err_w), 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--n")) {
            n = std.fmt.parseInt(u32, try nextArgVal(it, arg, err_w), 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--k")) {
            k = std.fmt.parseInt(u32, try nextArgVal(it, arg, err_w), 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--num-cus")) {
            num_cus = std.fmt.parseInt(u32, try nextArgVal(it, arg, err_w), 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--top-k")) {
            top_k = std.fmt.parseInt(usize, try nextArgVal(it, arg, err_w), 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_mode = true;
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try out.writeAll("Usage: kir pareto [--arch <gfx1030|gfx1100|...>] [--op dense_gemm|hi2_v5|hi2_v6|hi4] [--m <n>] [--n <n>] [--k <n>] [--num-cus <n>] [--top-k <n>] [--json]\n");
            return 0;
        } else {
            try err_w.print("Unknown pareto flag: {s}\n", .{arg});
            return 2;
        }
    }

    const arch_id = targets.parseArchName(arch_str) orelse {
        try err_w.print("Unsupported --arch: {s}\n", .{arch_str});
        return 2;
    };
    const op = planner.parseQuantOp(op_str) orelse {
        try err_w.print("Unsupported --op: {s} (expected dense_gemm, hi2_v5, hi2_v6, or hi4)\n", .{op_str});
        return 2;
    };
    const target = targets.specFor(arch_id);

    var pool = if (op == .dense_gemm)
        try planner.enumerateDenseGemmCandidates(allocator, target, m, n, k, num_cus)
    else
        try planner.enumerateQuantCandidates(allocator, target, op, m, n, k, num_cus);
    defer pool.deinit(allocator);

    var cands = try allocator.alloc(planner.ParetoCandidate, pool.schedules.len);
    defer allocator.free(cands);
    for (pool.schedules, 0..) |sc, i| {
        cands[i] = .{
            .schedule = sc,
            .metrics = planner.computeAnalyticalMetrics(sc, m, n, k, num_cus, null, null),
        };
    }

    const frontier = try planner.paretoPrune(allocator, cands);
    defer allocator.free(frontier);

    const shown = @min(top_k, frontier.len);
    if (json_mode) {
        try out.print(
            "{{\"arch\":\"{s}\",\"op\":\"{s}\",\"problem\":{{\"m\":{d},\"n\":{d},\"k\":{d}}},\"search_stats\":{{\"enumerated\":{d},\"valid\":{d},\"pareto_survivors\":{d}}},\"candidates\":[",
            .{ target.name(), op.name(), m, n, k, pool.enumerated, pool.schedules.len, frontier.len },
        );
        for (frontier[0..shown], 0..) |c, idx| {
            if (idx > 0) try out.writeByte(',');
            const p = c.schedule.problem;
            const mt = c.metrics;
            try out.writeAll("{\"rank\":");
            try out.print("{d},\"kernel\":", .{c.rank});
            try writeJsonStr(out, p.name);
            try out.print(
                ",\"params\":{{\"bm\":{d},\"bn\":{d},\"bk\":{d},\"tm\":{d},\"tn\":{d},\"nbuf\":{d},\"srp\":{d},\"b_rot\":{d},\"split_k\":{s}}},\"analytical\":{{\"mma_op\":\"{s}\",\"vgpr_estimate\":{d},\"vgpr_alloc\":{d},\"lds_bytes\":{d},\"vgpr_waves_per_simd\":{d},\"lds_waves_per_simd\":{d},\"effective_waves_per_simd\":{d},\"vgpr_headroom_to_cliff\":{d},\"tile_ai\":{d:.4},\"cu_efficiency\":{d:.6},\"fits_l1\":{s},\"fits_l2\":{s},\"fits_l3\":{s},\"use_slc\":{s},\"est_score\":{d:.4}}}}}",
                .{
                    p.bm,
                    p.bn,
                    p.bk,
                    p.tm,
                    p.tn,
                    p.nbuf,
                    c.schedule.srp,
                    p.b_rot,
                    if (p.split_k) "true" else "false",
                    mt.mma_op.name(),
                    mt.vgpr_estimate,
                    mt.vgpr_alloc,
                    mt.lds_bytes,
                    mt.vgpr_waves_per_simd,
                    mt.lds_waves_per_simd,
                    mt.effective_waves_per_simd,
                    mt.vgpr_headroom_to_cliff,
                    mt.tile_ai,
                    mt.cu_efficiency,
                    if (mt.fits_l1) "true" else "false",
                    if (mt.fits_l2) "true" else "false",
                    if (mt.fits_l3) "true" else "false",
                    if (mt.use_slc) "true" else "false",
                    mt.est_score,
                },
            );
        }
        try out.writeAll("]}\n");
        return 0;
    }

    try out.print(
        "[HIX2-KIR PARETO] arch={s} shape=({d},{d},{d}) enumerated={d} valid={d} pareto_survivors={d}\n",
        .{ target.name(), m, n, k, pool.enumerated, pool.schedules.len, frontier.len },
    );
    for (frontier[0..shown]) |c| {
        const mt = c.metrics;
        try out.print(
            "  #{d} {s}: mma={s} vgpr={d}({d}w/simd,cliff+{d}) lds={d}B({d}w/simd) eff={d}w/simd sk={d} score={d:.4}\n",
            .{
                c.rank,
                c.schedule.problem.name,
                mt.mma_op.name(),
                mt.vgpr_alloc,
                mt.vgpr_waves_per_simd,
                mt.vgpr_headroom_to_cliff,
                mt.lds_bytes,
                mt.lds_waves_per_simd,
                mt.effective_waves_per_simd,
                mt.split_k_factor,
                mt.est_score,
            },
        );
    }
    return 0;
}

pub fn main(init: std.process.Init) !u8 {
    const allocator = init.gpa;
    const io = init.io;

    var stdout_buf: [8192]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    const out = &stdout_w.interface;
    defer out.flush() catch {};

    var stderr_buf: [4096]u8 = undefined;
    var stderr_w = std.Io.File.stderr().writerStreaming(io, &stderr_buf);
    const err_w = &stderr_w.interface;
    defer err_w.flush() catch {};

    var arg_it = std.process.Args.iterate(init.minimal.args);
    _ = arg_it.next(); // argv[0]

    const sub = arg_it.next() orelse {
        try printUsage(out);
        return 2;
    };

    if (std.mem.eql(u8, sub, "--help") or std.mem.eql(u8, sub, "-h")) {
        try printUsage(out);
        return 0;
    } else if (std.mem.eql(u8, sub, "emit")) {
        return cmdEmit(allocator, io, &arg_it, out, err_w);
    } else if (std.mem.eql(u8, sub, "check-isa")) {
        return cmdCheckIsa(allocator, io, &arg_it, out, err_w);
    } else if (std.mem.eql(u8, sub, "verify-isa")) {
        return cmdVerifyIsa(allocator, io, &arg_it, out, err_w);
    } else if (std.mem.eql(u8, sub, "pareto")) {
        return cmdPareto(allocator, &arg_it, out, err_w);
    } else {
        try err_w.print("Unknown subcommand: {s}\n", .{sub});
        try printUsage(err_w);
        return 2;
    }
}

// ===========================================================================
// Unit tests
// ===========================================================================

test "all 8 canonical RDNA targets and vgprFileSpec aliases" {
    try std.testing.expectEqual(@as(usize, 8), targets.ALL_TARGETS.len);
    for (targets.ALL_TARGETS) |t| {
        try std.testing.expectEqual(@as(u32, 32), t.wave_size);
        try std.testing.expectEqual(@as(u32, 2), t.simds_per_cu);
        try std.testing.expectEqual(@as(u32, 32), t.lds_banks);
        try std.testing.expectEqual(@as(u32, 65536), t.lds_per_cu_bytes);
        try std.testing.expect(t.has_dot2_f16 and t.has_dot4_i8);
    }
    try std.testing.expectEqual(targets.ArchId.gfx1030, targets.parseArchName("gfx1032:xnack-").?);
    try std.testing.expectEqual(targets.ArchId.gfx1101, targets.parseArchName("gfx1102").?);
    const navi33 = targets.vgprFileSpec("gfx1102");
    try std.testing.expectEqual(@as(u32, 1024), navi33.vgprs_per_simd);
    try std.testing.expectEqual(@as(u32, 16), navi33.granule);
    const rdna4 = targets.specFor(.gfx1201);
    try std.testing.expectEqual(targets.ArchFamily.rdna4, rdna4.family);
    try std.testing.expectEqual(@as(u32, 8), rdna4.l2_mb);
    try std.testing.expectEqual(@as(u32, 64), rdna4.l3_infinity_cache_mb);
}

test "wave32 VGPR occupancy, LDS occupancy, and cliff headroom match check_isa tables" {
    for ([_][]const u8{ "gfx1030", "gfx1031", "gfx1032", "gfx1102", "gfx1150" }) |arch| {
        const o4 = planner.calcWave32OccupancyForMcpu(arch, 4);
        try std.testing.expectEqual(@as(u32, 16), o4.vgpr_alloc);
        try std.testing.expectEqual(@as(u32, 16), o4.waves_per_simd);
        const o65 = planner.calcWave32OccupancyForMcpu(arch, 65);
        try std.testing.expectEqual(@as(u32, 80), o65.vgpr_alloc);
        try std.testing.expectEqual(@as(u32, 12), o65.waves_per_simd);
        const o128 = planner.calcWave32OccupancyForMcpu(arch, 128);
        try std.testing.expectEqual(@as(u32, 128), o128.vgpr_alloc);
        try std.testing.expectEqual(@as(u32, 8), o128.waves_per_simd);
    }
    for ([_][]const u8{ "gfx1100", "gfx1101", "gfx1151", "gfx1200", "gfx1201" }) |arch| {
        const o96 = planner.calcWave32OccupancyForMcpu(arch, 96);
        try std.testing.expectEqual(@as(u32, 96), o96.vgpr_alloc);
        try std.testing.expectEqual(@as(u32, 16), o96.waves_per_simd);
        const o190 = planner.calcWave32OccupancyForMcpu(arch, 190);
        try std.testing.expectEqual(@as(u32, 192), o190.vgpr_alloc);
        try std.testing.expectEqual(@as(u32, 8), o190.waves_per_simd);
        const o248 = planner.calcWave32OccupancyForMcpu(arch, 248);
        try std.testing.expectEqual(@as(u32, 264), o248.vgpr_alloc);
        try std.testing.expectEqual(@as(u32, 5), o248.waves_per_simd);
    }

    try std.testing.expectEqual(@as(u32, 16), try planner.calcLdsOccupancyForMcpu("gfx1030", 0, 256));
    try std.testing.expectEqual(@as(u32, 4), try planner.calcLdsOccupancyForMcpu("gfx1030", 24576, 128));
    try std.testing.expectEqual(@as(u32, 8), try planner.calcLdsOccupancyForMcpu("gfx1030", 32768, 256));
    try std.testing.expectEqual(@as(u32, 4), try planner.calcLdsOccupancyForMcpu("gfx1030", 49152, 256));
    try std.testing.expectEqual(@as(u32, 0), try planner.calcLdsOccupancyForMcpu("gfx1100", 65537, 256));

    try std.testing.expectEqual(@as(u32, 0), planner.calcVgprHeadroomToCliffForMcpu("gfx1030", 64));
    try std.testing.expectEqual(@as(u32, 4), planner.calcVgprHeadroomToCliffForMcpu("gfx1030", 60));
    try std.testing.expectEqual(@as(u32, 24), planner.calcVgprHeadroomToCliffForMcpu("gfx1030", 168));
    try std.testing.expectEqual(@as(u32, 1), planner.calcVgprHeadroomToCliffForMcpu("gfx1100", 215));
    try std.testing.expectEqual(@as(u32, 8), planner.calcVgprHeadroomToCliffForMcpu("gfx1100", 248));
}

test "solveSchedule MMA selection, bank-free LDS checks, cache policy, and Pareto pruning" {
    const g2 = targets.specFor(.gfx1030);
    const g3 = targets.specFor(.gfx1100);
    const prob = planner.TileProblem{ .name = "g64x64", .bm = 64, .bn = 64, .bk = 64, .tm = 8, .tn = 4 };
    const s2 = try planner.solveSchedule(prob, g2, .{});
    const s3 = try planner.solveSchedule(prob, g3, .{});
    try std.testing.expectEqual(planner.MmaOp.dot2_f16, s2.mma_op);
    try std.testing.expectEqual(planner.MmaOp.wmma_f16, s3.mma_op);
    try std.testing.expect(s2.bank_conflict_free);

    // Reject unswizzled unpadded LDS and oversized double-buffer tile.
    const bad_lds = planner.TileProblem{ .name = "bad_lds", .bm = 64, .bn = 64, .bk = 64, .tm = 8, .tn = 4, .pad = 0, .swizzle = false };
    try std.testing.expectError(error.LdsBankConflict, planner.solveSchedule(bad_lds, g2, .{}));
    const huge = planner.TileProblem{ .name = "huge_lds", .bm = 128, .bn = 128, .bk = 128, .tm = 8, .tn = 16, .nbuf = 2 };
    try std.testing.expectError(error.LdsExceedsCuLimit, planner.solveSchedule(huge, g2, .{}));

    // Cache policy Split-K and SLC scaling
    const sk_prob = planner.TileProblem{ .name = "sk", .bm = 64, .bn = 64, .bk = 64, .tm = 8, .tn = 4, .split_k = true };
    const c36 = planner.planCachePolicy(g2, sk_prob, 256, 256, 8192, 36, 2);
    const c72 = planner.planCachePolicy(g2, sk_prob, 256, 256, 8192, 72, 2);
    const c96 = planner.planCachePolicy(g3, sk_prob, 256, 256, 8192, 96, 2);
    try std.testing.expect(c36.recommended_split_k < c72.recommended_split_k);
    try std.testing.expect(c72.recommended_split_k < c96.recommended_split_k);

    const cold = planner.planCachePolicy(g2, .{ .name = "dec", .bm = 32, .bn = 64, .bk = 64, .tm = 4, .tn = 4 }, 16, 16384, 8192, 72, 2);
    try std.testing.expect(cold.use_slc);

    // Pareto enumeration & pruning on dense_gemm
    var pool = try planner.enumerateDenseGemmCandidates(std.testing.allocator, g2, 64, 4096, 4096, null);
    defer pool.deinit(std.testing.allocator);
    var cands = try std.testing.allocator.alloc(planner.ParetoCandidate, pool.schedules.len);
    defer std.testing.allocator.free(cands);
    for (pool.schedules, 0..) |sc, i| {
        cands[i] = .{
            .schedule = sc,
            .metrics = planner.computeAnalyticalMetrics(sc, 64, 4096, 4096, null, null, null),
        };
    }
    const frontier = try planner.paretoPrune(std.testing.allocator, cands);
    defer std.testing.allocator.free(frontier);
    try std.testing.expect(frontier.len > 0);
    try std.testing.expect(frontier.len < pool.enumerated);
    try std.testing.expectEqual(@as(u32, 1), frontier[0].rank);
}

test "emit matches repo hix2_arch_spec.h, src/gpu/arch_spec.zig, and dense_gemm.hip byte-for-byte" {
    const drifts = try emit.writeOrCheck(std.testing.allocator, std.testing.io, .{ .check_only = true });
    defer {
        for (drifts) |d| std.testing.allocator.free(d);
        std.testing.allocator.free(drifts);
    }
    try std.testing.expectEqual(@as(usize, 0), drifts.len);
}

test "quant-family pareto enumeration and scoring across gfx1030, gfx1100, and gfx1201" {
    try std.testing.expectEqual(planner.QuantOp.dense_gemm, planner.parseQuantOp("dense_gemm").?);
    try std.testing.expectEqual(planner.QuantOp.hi2_v5, planner.parseQuantOp("hi2_v5").?);
    try std.testing.expectEqual(planner.QuantOp.hi2_v6, planner.parseQuantOp("hi2_v6").?);
    try std.testing.expectEqual(planner.QuantOp.hi4, planner.parseQuantOp("hi4").?);
    try std.testing.expect(planner.parseQuantOp("bogus") == null);

    var gfx1030_top_score: f64 = 0.0;
    var gfx1100_top_score: f64 = 0.0;
    for ([_]targets.ArchId{ .gfx1030, .gfx1100, .gfx1201 }) |aid| {
        const tgt = targets.specFor(aid);
        for ([_]planner.QuantOp{ .hi2_v5, .hi2_v6 }) |op| {
            var pool = try planner.enumerateQuantCandidates(std.testing.allocator, tgt, op, 512, 4096, 4096, tgt.default_cus);
            defer pool.deinit(std.testing.allocator);
            try std.testing.expect(pool.schedules.len > 0);
            try std.testing.expectEqual(pool.schedules.len, pool.enumerated);
            for (pool.schedules) |sc| {
                const expected_scheme: planner.QuantScheme = if (op == .hi2_v5) .hi2_v5 else .hi2_v6;
                try std.testing.expectEqual(expected_scheme, sc.quant.scheme);
                try std.testing.expect(sc.vgpr_estimate > sc.quant.extraVgprs());
            }
            var cands = try std.testing.allocator.alloc(planner.ParetoCandidate, pool.schedules.len);
            defer std.testing.allocator.free(cands);
            for (pool.schedules, 0..) |sc, i| {
                cands[i] = .{
                    .schedule = sc,
                    .metrics = planner.computeAnalyticalMetrics(sc, 512, 4096, 4096, tgt.default_cus, null, null),
                };
            }
            const frontier = try planner.paretoPrune(std.testing.allocator, cands);
            defer std.testing.allocator.free(frontier);
            try std.testing.expect(frontier.len > 0);
            try std.testing.expect(frontier.len <= pool.schedules.len);
            try std.testing.expectEqual(@as(u32, 1), frontier[0].rank);
            if (op == .hi2_v6 and aid == .gfx1030) gfx1030_top_score = frontier[0].metrics.est_score;
            if (op == .hi2_v6 and aid == .gfx1100) gfx1100_top_score = frontier[0].metrics.est_score;
        }
        var hi4_pool = try planner.enumerateQuantCandidates(std.testing.allocator, tgt, .hi4, 64, 4096, 4096, null);
        defer hi4_pool.deinit(std.testing.allocator);
        if (tgt.has_dot8_i4) {
            try std.testing.expect(hi4_pool.schedules.len > 0);
            for (hi4_pool.schedules) |sc| {
                try std.testing.expectEqual(planner.QuantScheme.i4, sc.quant.scheme);
            }
        } else {
            try std.testing.expectEqual(@as(usize, 0), hi4_pool.schedules.len);
            try std.testing.expect(hi4_pool.enumerated > 0);
        }
    }
    try std.testing.expect(gfx1100_top_score > gfx1030_top_score);
}

test "synthetic ELF64 .hsaco .kd VGPR decode, NT_AMDGPU_METADATA MsgPack, and audit report gates" {
    // Build a minimal valid ELF64 little-endian binary containing:
    //   - PT_NOTE with MsgPack NT_AMDGPU_METADATA for "k_test"
    //   - .rodata holding 64-byte kernel descriptor with rsrc1.vgprs=9 at +0x30 (80 wave32 / 40 wave64 VGPRs)
    //   - .strtab + .symtab with symbol "k_test.kd"
    var mp: std.ArrayList(u8) = .empty;
    defer mp.deinit(std.testing.allocator);
    // MsgPack map(1): {"amdhsa.kernels": [ { ... } ]}
    try mp.appendSlice(std.testing.allocator, &.{ 0x81, 0xae }); // str(14) "amdhsa.kernels"
    try mp.appendSlice(std.testing.allocator, "amdhsa.kernels");
    try mp.appendSlice(std.testing.allocator, &.{ 0x91, 0x88 }); // arr(1), map(8)
    // .name = "k_test"
    try mp.append(std.testing.allocator, 0xa5);
    try mp.appendSlice(std.testing.allocator, ".name");
    try mp.append(std.testing.allocator, 0xa6);
    try mp.appendSlice(std.testing.allocator, "k_test");
    // .vgpr_count = 78
    try mp.append(std.testing.allocator, 0xab);
    try mp.appendSlice(std.testing.allocator, ".vgpr_count");
    try mp.append(std.testing.allocator, 78);
    // .sgpr_count = 40
    try mp.append(std.testing.allocator, 0xab);
    try mp.appendSlice(std.testing.allocator, ".sgpr_count");
    try mp.append(std.testing.allocator, 40);
    // .vgpr_spill_count = 0
    try mp.append(std.testing.allocator, 0xb1);
    try mp.appendSlice(std.testing.allocator, ".vgpr_spill_count");
    try mp.append(std.testing.allocator, 0);
    // .sgpr_spill_count = 0
    try mp.append(std.testing.allocator, 0xb1);
    try mp.appendSlice(std.testing.allocator, ".sgpr_spill_count");
    try mp.append(std.testing.allocator, 0);
    // .wavefront_size = 32
    try mp.append(std.testing.allocator, 0xaf);
    try mp.appendSlice(std.testing.allocator, ".wavefront_size");
    try mp.append(std.testing.allocator, 32);
    // .group_segment_fixed_size = 24576 (0x6000 -> uint16 0xcd 0x60 0x00)
    try mp.append(std.testing.allocator, 0xb9);
    try mp.appendSlice(std.testing.allocator, ".group_segment_fixed_size");
    try mp.appendSlice(std.testing.allocator, &.{ 0xcd, 0x60, 0x00 });
    // .private_segment_fixed_size = 0
    try mp.append(std.testing.allocator, 0xbb);
    try mp.appendSlice(std.testing.allocator, ".private_segment_fixed_size");
    try mp.append(std.testing.allocator, 0);

    // Layout:
    //   0x0000..0x0040: Elf64_Ehdr (64B)
    //   0x0040..0x0078: 1 x Elf64_Phdr (56B, PT_NOTE)
    //   0x0080..note_end: Note ("AMDGPU\0\0" + mp padded to 4B)
    //   0x0200..0x0240: .rodata (64B KD, rsrc1=9 at +0x30)
    //   0x0240..0x0250: .strtab ("\0k_test.kd\0")
    //   0x0250..0x0280: .symtab (2 x 24B Elf64_Sym)
    //   0x0280..0x0380: 4 x 64B Elf64_Shdr (null, .rodata, .strtab, .symtab)
    var elf: [0x380]u8 = @splat(0);
    @memcpy(elf[0..4], "\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    std.mem.writeInt(u16, elf[16..18], 3, .little); // ET_DYN
    std.mem.writeInt(u16, elf[18..20], 224, .little); // EM_AMDGPU
    std.mem.writeInt(u64, elf[32..40], 0x40, .little); // e_phoff
    std.mem.writeInt(u64, elf[40..48], 0x280, .little); // e_shoff
    std.mem.writeInt(u16, elf[54..56], 56, .little); // e_phentsize
    std.mem.writeInt(u16, elf[56..58], 1, .little); // e_phnum
    std.mem.writeInt(u16, elf[58..60], 64, .little); // e_shentsize
    std.mem.writeInt(u16, elf[60..62], 4, .little); // e_shnum

    const note_off: usize = 0x80;
    const namesz: u32 = 7; // "AMDGPU\0"
    const descsz: u32 = @intCast(mp.items.len);
    const note_filesz: usize = 12 + 8 + ((descsz + 3) & ~@as(u32, 3));
    std.debug.assert(note_off + note_filesz <= 0x200);
    std.mem.writeInt(u32, elf[0x40..0x44], verify_isa.PT_NOTE, .little);
    std.mem.writeInt(u64, elf[0x48..0x50], note_off, .little);
    std.mem.writeInt(u64, elf[0x60..0x68], note_filesz, .little);
    std.mem.writeInt(u64, elf[0x68..0x70], note_filesz, .little);

    std.mem.writeInt(u32, elf[note_off..][0..4], namesz, .little);
    std.mem.writeInt(u32, elf[note_off + 4 ..][0..4], descsz, .little);
    std.mem.writeInt(u32, elf[note_off + 8 ..][0..4], verify_isa.NT_AMDGPU_METADATA, .little);
    @memcpy(elf[note_off + 12 ..][0..7], "AMDGPU\x00");
    @memcpy(elf[note_off + 20 ..][0..descsz], mp.items);

    // .rodata at 0x200 (vaddr 0x1000), rsrc1 = 9 -> (9+1)*8 = 80 VGPRs in Wave32
    std.mem.writeInt(u32, elf[0x230..0x234], 9, .little);

    // .strtab at 0x240: "\x00k_test.kd\x00"
    @memcpy(elf[0x241..0x24b], "k_test.kd\x00");

    // .symtab[1] at 0x268: st_name=1, st_shndx=1 (.rodata), st_value=0x1000
    std.mem.writeInt(u32, elf[0x268..0x26c], 1, .little);
    std.mem.writeInt(u16, elf[0x26e..0x270], 1, .little);
    std.mem.writeInt(u64, elf[0x270..0x278], 0x1000, .little);

    // Shdr[1] (.rodata): sh_type=1, sh_addr=0x1000, sh_offset=0x200, sh_size=0x40
    std.mem.writeInt(u32, elf[0x2c4..0x2c8], 1, .little);
    std.mem.writeInt(u64, elf[0x2d0..0x2d8], 0x1000, .little);
    std.mem.writeInt(u64, elf[0x2d8..0x2e0], 0x200, .little);
    std.mem.writeInt(u64, elf[0x2e0..0x2e8], 0x40, .little);

    // Shdr[2] (.strtab): sh_type=3, sh_offset=0x240, sh_size=0x10
    std.mem.writeInt(u32, elf[0x304..0x308], 3, .little);
    std.mem.writeInt(u64, elf[0x318..0x320], 0x240, .little);
    std.mem.writeInt(u64, elf[0x320..0x328], 0x10, .little);

    // Shdr[3] (.symtab): sh_type=2, sh_offset=0x250, sh_size=0x30, sh_link=2, sh_entsize=24
    std.mem.writeInt(u32, elf[0x344..0x348], verify_isa.SHT_SYMTAB, .little);
    std.mem.writeInt(u64, elf[0x358..0x360], 0x250, .little);
    std.mem.writeInt(u64, elf[0x360..0x368], 0x30, .little);
    std.mem.writeInt(u32, elf[0x368..0x36c], 2, .little);
    std.mem.writeInt(u64, elf[0x378..0x380], 24, .little);

    const meta = try verify_isa.parseElfKernelMetadata(std.testing.allocator, &elf, "k_test");
    try std.testing.expectEqual(@as(u32, 78), meta.vgpr_count);
    try std.testing.expectEqual(@as(u32, 24576), meta.group_segment_fixed_size);
    try std.testing.expectEqual(@as(u32, 80), try verify_isa.readKdAllocatedVgprs(&elf, "k_test", 32));
    try std.testing.expectEqual(@as(u32, 40), try verify_isa.readKdAllocatedVgprs(&elf, "k_test", 64));

    const clean_disasm = "0000 <k_test>:\n    v_dot2_f32_f16 v0, v1, v2, v0\n    s_endpgm\n";
    var ok_rep = try verify_isa.buildAuditReport(std.testing.allocator, .{
        .kernel_name = "k_test",
        .mcpu = "gfx1030",
        .meta = meta,
        .kd_vgprs = 80,
        .max_vgprs = 128,
        .k_dis = clean_disasm,
        .require_insns = &.{"v_dot2_f32_f16"},
        .threads_per_wg = 128,
        .expected_waves_per_simd = 4,
        .max_occupancy_delta = 0,
    });
    defer ok_rep.deinit(std.testing.allocator);
    try std.testing.expect(ok_rep.passed);
    try std.testing.expectEqual(@as(u32, 12), ok_rep.vgpr_waves_per_simd);
    try std.testing.expectEqual(@as(u32, 4), ok_rep.lds_waves_per_simd.?);
    try std.testing.expectEqual(@as(u32, 4), ok_rep.effective_waves_per_simd);
    try std.testing.expectEqual(@as(i32, 0), ok_rep.occupancy_delta.?);

    // Reject spills, forbidden instructions, and occupancy regression.
    var bad_meta = meta;
    bad_meta.vgpr_spill_count = 2;
    bad_meta.vgpr_count = 196;
    bad_meta.group_segment_fixed_size = 16384;
    var bad_rep = try verify_isa.buildAuditReport(std.testing.allocator, .{
        .kernel_name = "k_test",
        .mcpu = "gfx1030",
        .meta = bad_meta,
        .kd_vgprs = 200,
        .max_vgprs = 128,
        .k_dis = "0000 <k_test>:\n    flat_load_b128 v[0:3], v[4:5]\n    s_endpgm\n",
        .require_insns = &.{"v_dot2_f32_f16"},
        .threads_per_wg = 128,
        .expected_waves_per_simd = 8,
        .max_occupancy_delta = 0,
    });
    defer bad_rep.deinit(std.testing.allocator);
    try std.testing.expect(!bad_rep.passed);
    try std.testing.expect(bad_rep.errors.len >= 4);
}

test "Tier-1 AMDGCN CFG verifier: double-buffered GEMM, divergent EXEC barrier, LDS, shuffles, P2P, objdump" {
    const dbuf_asm =
        \\        .text
        \\        .globl hix2_dense_gemm_dbuf
        \\        .type hix2_dense_gemm_dbuf,@function
        \\hix2_dense_gemm_dbuf:
        \\        buffer_load_dwordx4 v[4:7], v0, s[0:3], 0 offen
        \\        s_waitcnt vmcnt(0)
        \\        ds_write_b128 v1, v[4:7] offset:0
        \\        s_waitcnt lgkmcnt(0)
        \\        s_barrier
        \\.LBB0_1:
        \\        ds_read_b64 v[8:9], v1 offset:0
        \\        buffer_load_dwordx4 v[4:7], v0, s[0:3], s4 offen
        \\        s_waitcnt vmcnt(0)
        \\        ds_write_b128 v2, v[4:7] offset:8192
        \\        s_waitcnt lgkmcnt(0)
        \\        s_barrier
        \\        ds_read_b64 v[10:11], v2 offset:8192
        \\        ds_write_b128 v1, v[4:7] offset:0
        \\        s_waitcnt lgkmcnt(0)
        \\        s_barrier
        \\        s_add_i32 s5, s5, -1
        \\        s_cmp_gt_i32 s5, 0
        \\        s_cbranch_scc1 .LBB0_1
        \\        s_endpgm
    ;
    var r_dbuf = try verify_isa.verifyAsmText(std.testing.allocator, dbuf_asm, .{ .kernel = "hix2_dense_gemm_dbuf" });
    defer r_dbuf.deinit();
    try std.testing.expect(r_dbuf.passed);
    try std.testing.expectEqual(@as(usize, 3), r_dbuf.kernels[0].stats.barriers);
    try std.testing.expectEqual(@as(usize, 1), r_dbuf.kernels[0].stats.back_edges);
    try std.testing.expectEqual(@as(u32, 0), r_dbuf.kernels[0].stats.max_exec_depth);

    const bad_div =
        \\bad_div_bar:
        \\        v_cmp_lt_u32_e32 vcc_lo, v0, 16
        \\        s_and_saveexec_b32 s4, vcc_lo
        \\        s_cbranch_execz .L_skip
        \\        s_barrier
        \\.L_skip:
        \\        s_or_b32 exec_lo, exec_lo, s4
        \\        s_endpgm
    ;
    var r_div = try verify_isa.verifyAsmText(std.testing.allocator, bad_div, .{ .kernel = "bad_div_bar" });
    defer r_div.deinit();
    try std.testing.expect(!r_div.passed);
    try std.testing.expectEqualStrings("divergent_barrier", r_div.kernels[0].diagnostics[0].rule);

    const shuf_asm =
        \\k_wave_shuffle:
        \\        ds_bpermute_b32 v2, v1, v0
        \\        ds_swizzle_b32 v3, v2 offset:0x1f
        \\        s_waitcnt lgkmcnt(0)
        \\        s_endpgm
    ;
    var r_shuf = try verify_isa.verifyAsmText(std.testing.allocator, shuf_asm, .{ .kernel = "k_wave_shuffle" });
    defer r_shuf.deinit();
    try std.testing.expect(r_shuf.passed);
    try std.testing.expectEqual(@as(usize, 2), r_shuf.kernels[0].stats.ds_shuffles);
    try std.testing.expectEqual(@as(usize, 0), r_shuf.kernels[0].stats.ds_writes);

    const bad_p2p =
        \\k_p2p_bad:
        \\        buffer_store_dwordx4 v[0:3], v4, s[0:3], 0 offen
        \\        global_atomic_add v10, v[12:13], v14, off glc
        \\.L_spin:
        \\        global_load_dword v15, v[16:17], off
        \\        s_waitcnt vmcnt(0)
        \\        s_cbranch_scc1 .L_spin
        \\        s_endpgm
    ;
    var r_p2p = try verify_isa.verifyAsmText(std.testing.allocator, bad_p2p, .{ .kernel = "k_p2p_bad" });
    defer r_p2p.deinit();
    try std.testing.expect(!r_p2p.passed);
    try std.testing.expect(r_p2p.kernels[0].p2p_auto_triggered);
    var saw_vscnt = false;
    var saw_acq = false;
    var saw_sleep = false;
    for (r_p2p.kernels[0].diagnostics) |d| {
        if (std.mem.eql(u8, d.rule, "p2p_missing_wait_vscnt")) saw_vscnt = true;
        if (std.mem.eql(u8, d.rule, "p2p_missing_acquire_inv")) saw_acq = true;
        if (std.mem.eql(u8, d.rule, "p2p_spin_missing_sleep")) saw_sleep = true;
    }
    try std.testing.expect(saw_vscnt and saw_acq and saw_sleep);

    const objdump_txt =
        \\0000000000001000 <k_objdump_ok>:
        \\    s_mov_b32 s4, 0                                  // 000000001000: BE840080
        \\    ds_write_b128 v0, v[4:7]                         // 000000001004: D8D80000
        \\    s_waitcnt lgkmcnt(0)                             // 000000001008: BF8CC07F
        \\    s_barrier                                        // 00000000100C: BF8A0000
        \\    ds_read_b64 v[8:9], v0                           // 000000001010: D8D60000
        \\    s_endpgm                                         // 000000001014: BF810000
    ;
    var r_obj = try verify_isa.verifyAsmText(std.testing.allocator, objdump_txt, .{ .kernel = "k_objdump_ok" });
    defer r_obj.deinit();
    try std.testing.expect(r_obj.passed);
    try std.testing.expectEqual(@as(usize, 1), r_obj.kernels[0].stats.ds_writes);
    try std.testing.expectEqual(@as(usize, 1), r_obj.kernels[0].stats.ds_reads);
}
