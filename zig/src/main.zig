const std = @import("std");
const abi = @import("abi");
const build_options = @import("build_options");
const util_mod = @import("util");
pub const hix2_has_cpu_simd_objs = true;
const cpu_isa = @import("cpu/isa.zig");
const cpu_pool = @import("cpu/pool.zig");
const moe_expert = @import("cpu/moe_expert.zig");
const hal = @import("hal/hal.zig");
const kfd_aql = @import("hal/kfd_aql.zig");
const hip_thin = @import("hal/hip_thin.zig");
const cpu_hal = @import("hal/cpu_hal.zig");
const elf_hsaco = @import("hal/elf_hsaco.zig");
const safetensors = @import("loader/safetensors.zig");
const hi2 = @import("loader/hi2_repack.zig");
const hix2pack = @import("loader/hix2pack.zig");
const model_pack = @import("model/pack.zig");
const pack_inkling2 = @import("model/inkling2/pack.zig");
const pack_inkling2_test = @import("model/inkling2/pack_test.zig");
const hf_hub = @import("loader/hf_hub.zig");
const model_config = @import("loader/model_config.zig");
const model_resolver = @import("cli/model_resolver.zig");
const tokenizer = @import("loader/tokenizer.zig");
const arena = @import("mem/arena.zig");
const hazards = @import("mem/hazards.zig");
const vpage = @import("mem/vpage.zig");
const vpage_test = @import("mem/vpage_test.zig");
const kv_offload = @import("mem/kv_offload.zig");
const kv_offload_test = @import("mem/kv_offload_test.zig");
const expert_pager = @import("mem/expert_pager.zig");
const inkling2_expert_pager = @import("model/inkling2/expert_pager.zig");
const moe_offload_test = @import("mem/moe_offload_test.zig");
const kv_conv_pager = @import("model/inkling2/kv_conv_pager.zig");
const radix_tree = @import("mem/radix_tree.zig");
const backend_mod = @import("model/backend.zig");
const layer0 = @import("model/inkling2/layer0.zig");
const hi2_v5_test = @import("model/hi2_v5_test.zig");
const qwen4_test = @import("model/qwen4/test_ops.zig");
const qwen4_runner = @import("model/qwen4/runner.zig");
const qwen4_e2e_test = @import("model/qwen4/e2e_test.zig");
const qwen4_vision_test = @import("model/qwen4/vision_test.zig");
const qwen4_tp_test = @import("model/qwen4/tp_test.zig");
const qwen4_kernel_bench = @import("model/qwen4/kernel_bench.zig");
const lfm3_test = @import("model/lfm3/test_ops.zig");
const lfm3_golden = @import("model/lfm3/golden_test.zig");
const lfm3_vision_test = @import("model/lfm3/vision_test.zig");
const lfm3_audio_test = @import("model/lfm3/audio_test.zig");
const lfm3_speech_test = @import("model/lfm3/speech_test.zig");
const lfm3_bench = @import("model/lfm3/bench.zig");
const lfm3_engine = @import("model/lfm3/engine.zig");
const vektor1_config = @import("model/vektor1/config.zig");
const vektor1_runner = @import("model/vektor1/runner.zig");
const vektor1_test = @import("model/vektor1/test_ops.zig");
const decode = @import("model/inkling2/decode.zig");
const decode_test = @import("model/inkling2/decode_test.zig");
const prefill = @import("model/inkling2/prefill.zig");
const prefill_test = @import("model/inkling2/prefill_test.zig");
const batched_decode = @import("model/inkling2/batched_decode.zig");
const batched_decode_test = @import("model/inkling2/batched_decode_test.zig");
const dspark = @import("model/inkling2/dspark.zig");
const dspark_test = @import("model/inkling2/dspark_test.zig");
const multimodal_decode = @import("server/multimodal_decode.zig");
const openai_anthropic = @import("server/openai_anthropic.zig");
const io_uring_http = @import("server/io_uring_http.zig");
const continuous_batch = @import("model/inkling2/engine.zig");
const continuous_batch_bench = @import("model/inkling2/engine_bench.zig");
const p2p_tp = @import("sched/p2p_tp.zig");
const ebpf_monitor = @import("sched/ebpf_monitor.zig");
const vcn = @import("hal/vcn.zig");
const vision = @import("model/inkling2/vision.zig");
const vision_test = @import("model/inkling2/vision_test.zig");
const cli_args = @import("cli/args.zig");
const cli_suites = @import("cli/suites.zig");
const cli_serve = @import("cli/serve.zig");
const cli_graphs_bench = @import("cli/graphs_bench.zig");

const nowNs = util_mod.common.nowNs;

comptime {
    if (@sizeOf(abi.Hix2PingArgs) != 16) @compileError("Hix2PingArgs size mismatch");
    if (@sizeOf(abi.Hix2Fwht128Args) != 32) @compileError("Hix2Fwht128Args size mismatch");
    if (@sizeOf(abi.Hix2FwhtScaleArgs) != 48) @compileError("Hix2FwhtScaleArgs size mismatch");
    if (@sizeOf(abi.Hix2GemvArgs) != 112) @compileError("Hix2GemvArgs size mismatch");
}

fn resolveAssetDir(io: std.Io, override: ?[]const u8, local_rel: []const u8, local_probe: []const u8, opt_dir: []const u8, opt_probe: []const u8) []const u8 {
    if (override) |d| return d;
    if (std.Io.Dir.cwd().statFile(io, local_probe, .{})) |_| return local_rel else |_| {}
    if (std.Io.Dir.cwd().statFile(io, opt_probe, .{})) |_| return opt_dir else |_| {}
    return local_rel;
}

fn probeHsacoRoot(io: std.Io, root_dir: []const u8) bool {
    var buf: [128]u8 = undefined;
    const flat_probe = std.fmt.bufPrint(&buf, "{s}/doorbell_ping.hsaco", .{root_dir}) catch return false;
    if (std.Io.Dir.cwd().statFile(io, flat_probe, .{})) |_| return true else |_| {}
    for (build_options.gpu_arches) |arch| {
        const arch_probe = std.fmt.bufPrint(&buf, "{s}/{s}/doorbell_ping.hsaco", .{ root_dir, arch }) catch continue;
        if (std.Io.Dir.cwd().statFile(io, arch_probe, .{})) |_| return true else |_| {}
    }
    return false;
}

fn resolveHsacoDir(io: std.Io, override: ?[]const u8) []const u8 {
    if (override) |d| return d;
    if (probeHsacoRoot(io, "zig-out/hsaco")) return "zig-out/hsaco";
    if (probeHsacoRoot(io, "/opt/hix2/hsaco")) return "/opt/hix2/hsaco";
    return "zig-out/hsaco";
}

fn isCompiledArch(arch: []const u8) bool {
    for (build_options.gpu_arches) |compiled| {
        if (std.mem.eql(u8, compiled, arch)) return true;
    }
    return false;
}

fn makeCommonServeOpts(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    pack_file_path: ?[]const u8,
    tokenizer_path: ?[]const u8,
    served_model_name: []const u8,
    active_model_cfg: model_config.ModelConfig,
    default_eos_id: ?u32,
    gpu_list: []const u32,
    cli: cli_args.CliConfig,
) cli_serve.CommonServeOpts {
    return .{
        .allocator = allocator,
        .io = io,
        .device = device,
        .q = q,
        .hsaco_dir = hsaco_dir,
        .topo = topo,
        .mem_kind = mem_kind,
        .backend_kind = cli.backend_kind,
        .pack_file_path = pack_file_path,
        .tokenizer_path = tokenizer_path,
        .served_model_name = served_model_name,
        .active_model_cfg = active_model_cfg,
        .default_eos_id = default_eos_id,
        .tp_world = cli.tp_world,
        .gpu_ids = gpu_list,
        .gpu_mem_util = cli.gpu_mem_util,
        .max_seq_len_opt = cli.max_seq_len_opt,
        .max_active_seqs = cli.max_active_seqs,
        .ram_budget_mb = cli.ram_budget_mb,
        .kv_resident_tokens = cli.kv_resident_tokens,
        .kv_host_tokens = cli.kv_host_tokens,
        .spill_dir = cli.spill_dir,
        .speculator_mode = cli.speculator_mode,
        .mtp_model_spec = cli.mtp_model_spec,
        .dflash2_model_spec = cli.dflash2_model_spec,
        .serve_host = cli.serve_host,
        .serve_port = cli.serve_port,
        .run_test_server = cli.run_test_server,
        .run_serve = cli.isServe(),
        .autotune_mode = cli.autotune_mode,
        .tune_cache_dir = cli.tune_cache_dir,
    };
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var stdout_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    const out = &stdout_w.interface;
    defer out.flush() catch {};

    var cli = cli_args.CliConfig{};
    const em = init.environ_map;
    try cli_args.applyEnv(&cli, em);

    var arg_it = std.process.Args.iterate(init.minimal.args);
    _ = arg_it.next(); // argv[0]
    try cli_args.applyArgs(&cli, &arg_it, out);
    if (cli.prof_mode != .off) {
        @import("sched/prof.zig").setCliProfMode(cli.prof_mode);
    }
    if (cli.show_help) {
        try cli_args.printUsage(cli.command, out);
        return;
    }

    const run_smoke = cli.run_smoke;
    const has_gpu_action = cli.hasGpuAction();

    if (cli.run_test_lfm3 and cli.run_test_qwen4_vision and (cli.golden_dir != null or cli.model_spec != null)) {
        try out.print("Error: 'lfm3' and 'qwen4-vision' use different --model/--golden-dir formats; run them separately when passing fixtures\n", .{});
        return error.InvalidArgs;
    }

    if (cli.run_test_qwen4_vision and cli.golden_dir != null) {
        const mdir = cli.model_spec orelse {
            try out.print("Error: 'hix2 test qwen4-vision' with --golden-dir requires --model <local-hf-checkpoint-dir> containing config.json\n", .{});
            return error.InvalidArgs;
        };
        const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{std.mem.trimEnd(u8, mdir, "/")});
        defer allocator.free(cfg_path);
        _ = std.Io.Dir.cwd().statFile(io, cfg_path, .{}) catch {
            try out.print("Error: 'hix2 test qwen4-vision' with --golden-dir requires --model <local-hf-checkpoint-dir> containing config.json (missing '{s}')\n", .{cfg_path});
            return error.InvalidArgs;
        };
    }

    if (cli.run_test_hf) {
        const hf_repo = cli.test_hf_repo orelse cli.model_spec orelse {
            try out.print("Error: 'hix2 test hf' requires <org/repo> or --model <org/repo>\n", .{});
            return error.InvalidArgs;
        };
        try model_resolver.runHfSelfTest(allocator, io, em, hf_repo, cli.revision_opt, cli.hf_token_opt, cli.cache_dir_opt, cli.offline_mode, out);
        if (!has_gpu_action and !cli.run_test_loader and cli.pack_model_dir == null) return;
    }

    if (cli.pack_model_dir) |pmd| {
        const owned_pack_out: ?[]u8 = if (cli.pack_out_path == null)
            try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{std.mem.trimEnd(u8, pmd, "/")})
        else
            null;
        defer if (owned_pack_out) |p| allocator.free(p);
        const pout = cli.pack_out_path orelse owned_pack_out.?;
        const hdr = try model_pack.packCheckpointAtomic(allocator, pmd, pout, out);
        try out.print("[PASS] pack_model ({s} -> {s}): entries={d} payload_bytes={d} flags=0x{x} layout=single-copy\n", .{
            pmd, pout, hdr.num_entries, hdr.payload_bytes, hdr.meta.flags,
        });
        if (cli.prune_safetensors) {
            const st = try model_resolver.pruneSafetensorsInDir(allocator, io, pmd, pout);
            try out.print("[prune] removed {d} safetensors file(s), freed {d} MiB\n", .{ st.files_removed, st.bytes_freed / (1024 * 1024) });
        }
        try out.flush();
        return;
    }

    if (cli.run_test_loader) {
        try pack_inkling2_test.runLoaderSelfTest(allocator, cli.model_spec, out);
        if (cli.tokenizer_path) |tp| {
            try tokenizer.runTokenizerSelfTest(allocator, tp, out);
        }
        if (!has_gpu_action) return;
    }

    // Resolve model config early so Qwen4-only runs skip loading Inkling2 HSACOs.
    var resolved_model_opt: ?model_resolver.ResolvedModel = null;
    defer if (resolved_model_opt) |*rm| rm.deinit();
    var served_model_name: []const u8 = cli.served_model_name_opt orelse "inkling-2-mini";
    var active_model_cfg: model_config.ModelConfig = .{};
    var pack_file_path: ?[]const u8 = null;
    var tokenizer_path = cli.tokenizer_path;

    if (cli.shouldResolveModel()) {
        resolved_model_opt = try model_resolver.resolveAndPrepareModel(
            allocator,
            io,
            em,
            .{
                .model_spec = cli.model_spec,
                .pack_file_override = null,
                .model_dir_override = null,
                .tokenizer_override = tokenizer_path,
                .served_model_name_override = cli.served_model_name_opt,
                .revision = cli.revision_opt,
                .cache_dir = cli.cache_dir_opt,
                .hf_token = cli.hf_token_opt,
                .offline = cli.offline_mode,
                .prune_safetensors = cli.prune_safetensors,
            },
            out,
        );
        const rm = &resolved_model_opt.?;
        pack_file_path = rm.pack_path;
        if (tokenizer_path == null) tokenizer_path = rm.tokenizer_path;
        served_model_name = rm.served_model_name;
        active_model_cfg = rm.config;
    }
    if (cli.max_seq_len_opt) |ms| {
        if (ms > active_model_cfg.max_position_embeddings) return error.InvalidArgs;
    }
    const default_eos_id: ?u32 = active_model_cfg.eos_token_id;
    const is_qwen4_serve = (cli.run_test_server or cli.isServe()) and active_model_cfg.arch == .qwen4_moe;
    const is_lfm3_serve = cli.isServe() and active_model_cfg.arch == .lfm3_omni;
    const need_inkling2_serve = (cli.run_test_server or cli.isServe()) and !is_qwen4_serve and !is_lfm3_serve;

    if (!has_gpu_action and cli.run_test_vektor1) {
        const zero_rocm = try cli_suites.checkNoRocmLoaded(io, allocator);
        try out.print("[hix2-smoke] zero_rocm_maps={}\n", .{zero_rocm});
        if (!zero_rocm) return error.RocmLeak;
        try vektor1_test.runSelfTests(allocator, cli.cpu_isa_opt, cli.cpu_threads, out);
        return;
    }

    if (cli.gpu_arch_opt) |req_arch| {
        if (cli.backend_kind != .cpu and !isCompiledArch(req_arch)) {
            try out.print("Error: --arch '{s}' is not compiled into this binary (available:", .{req_arch});
            for (build_options.gpu_arches) |a| {
                try out.print(" {s}", .{a});
            }
            try out.print(")\n", .{});
            return error.InvalidArgs;
        }
    }

    const hsaco_dir = resolveHsacoDir(io, cli.hsaco_dir_opt);
    const gpu_list = try cli_args.resolveGpuList(&cli, allocator, out);
    defer allocator.free(gpu_list);

    var cpu_dev_opt: ?*cpu_hal.CpuHal = null;
    const device = switch (cli.backend_kind) {
        .kfd_aql => (try kfd_aql.KfdAql.createWithArch(allocator, cli.gpu_arch_opt)).halHandle(),
        .hip_thin => (try hip_thin.HipThin.createWithArch(allocator, cli.gpu_arch_opt)).halHandle(),
        .cpu => blk_cpu: {
            const cd = try cpu_hal.CpuHal.create(allocator, cli.cpu_isa_opt, cli.cpu_threads);
            cpu_dev_opt = cd;
            break :blk_cpu cd.halHandle();
        },
    };
    defer device.deinit();

    const topo = try device.initDevices(gpu_list);
    if (cpu_dev_opt) |cd| {
        try out.print("[hix2-smoke] backend=cpu isa={s} threads={d}\n", .{
            @tagName(cd.isa),
            cd.active_threads,
        });
    } else {
        var arch_buf: [16]u8 = undefined;
        const active_arch = hal.formatGfxArch(topo.gpus[0].gfx_target, &arch_buf);
        if (topo.num_gpus == 1) {
            try out.print("[hix2-smoke] backend={s} arch={s} gpu={d} gpu_id={d} drm=renderD{d} simd={d}\n", .{
                @tagName(cli.backend_kind),
                active_arch,
                cli.gpu_idx,
                topo.gpus[0].gpu_id,
                topo.gpus[0].drm_render_minor,
                topo.gpus[0].simd_count,
            });
        } else {
            try out.print("[hix2-smoke] backend={s} arch={s} tp={d} gpus=", .{ @tagName(cli.backend_kind), active_arch, topo.num_gpus });
            for (0..topo.num_gpus) |r| {
                try out.print("{d}(id={d},bus=0x{x}){s}", .{
                    gpu_list[r],
                    topo.gpus[r].gpu_id,
                    (topo.gpus[r].location_id >> 8) & 0xFF,
                    if (r + 1 < topo.num_gpus) "," else "\n",
                });
            }
        }
    }

    if (cli.backend_kind == .kfd_aql or cli.backend_kind == .cpu) {
        const zero_rocm = try cli_suites.checkNoRocmLoaded(io, allocator);
        try out.print("[hix2-smoke] zero_rocm_maps={}\n", .{zero_rocm});
        if (!zero_rocm) return error.RocmLeak;
    }

    const ev_before = cli_suites.readEvictedMs(io, allocator);

    const q = try device.createQueue(0, .high);
    defer device.destroyQueue(q);

    const mem_kind: hal.MemKind = if (cli.backend_kind == .kfd_aql) .host_vram_bar else .device_cached;
    var sig = try device.allocSignal(0);
    defer device.freeSignal(0, sig);

    try device.submitBarrier(q, &.{}, &sig);
    try device.waitSignal(q, &sig, 5_000_000_000);

    var fwht_scale_k_opt: ?hal.KernelDesc = null;
    var gemv_k_opt: ?hal.KernelDesc = null;

    const need_inkling2_p3 = cli.run_test_prefill or cli.test_spec or cli.run_concurrency or
        cli.run_bench_decode_l3 or cli.run_bench_sched or cli.run_test_graphs or
        cli.run_bench_16k1k or cli.run_test_kv_offload or need_inkling2_serve or cli.run_test_real_inkling2;
    const need_p1b_or_later = cli.run_test_layer0 or cli.run_test_decode or cli.run_contract or need_inkling2_p3;

    if (run_smoke or need_p1b_or_later) {
        const fwht_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "fwht128_dpp.hsaco");
        const fwht_k = try device.getKernel(fwht_mod, "hix2_fwht128_f16");
        const fwht_scale_k = try device.getKernel(fwht_mod, "hix2_fwht128_scale_f16");

        const gemv_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_gemv.hsaco");
        const gemv_k = try device.getKernel(gemv_mod, "hix2_hi2_gemv_f16");

        fwht_scale_k_opt = fwht_scale_k;
        gemv_k_opt = gemv_k;

        if (run_smoke) {
            const ping_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "doorbell_ping.hsaco");
            const ping_k = try device.getKernel(ping_mod, "hix2_doorbell_ping");

            const ping_buf = try device.allocMem(0, 4096, mem_kind);
            defer device.freeMem(ping_buf);

            for (0..10) |w| {
                const val: u64 = 0xCAFE_0000 + w;
                const args = abi.Hix2PingArgs{ .out_va = ping_buf.va, .val = val };
                try device.submitKernel(q, ping_k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), &sig);
                try device.waitSignal(q, &sig, 5_000_000_000);
                var got: u64 = 0;
                try device.copyD2H(std.mem.asBytes(&got), ping_buf, 0);
                if (got != val + 1) {
                    try out.print("FAIL doorbell_ping: expected {x}, got {x}\n", .{ val + 1, got });
                    return error.VerificationFailed;
                }
            }

            const lat_ns = try allocator.alloc(i64, cli.iters);
            defer allocator.free(lat_ns);
            for (0..cli.iters) |it| {
                const args = abi.Hix2PingArgs{ .out_va = ping_buf.va, .val = it };
                const t0 = nowNs();
                try device.submitKernel(q, ping_k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), &sig);
                try device.waitSignal(q, &sig, 5_000_000_000);
                lat_ns[it] = @intCast(nowNs() - t0);
            }
            var got_last: u64 = 0;
            try device.copyD2H(std.mem.asBytes(&got_last), ping_buf, 0);
            if (got_last != cli.iters) return error.VerificationFailed;

            std.mem.sort(i64, lat_ns, {}, std.sort.asc(i64));
            try out.print("[PASS] doorbell_ping ({d} iters): min={d:.2} us  p50={d:.2} us  p99={d:.2} us\n", .{
                cli.iters,
                @as(f64, @floatFromInt(lat_ns[0])) / 1000.0,
                @as(f64, @floatFromInt(lat_ns[cli.iters / 2])) / 1000.0,
                @as(f64, @floatFromInt(lat_ns[(cli.iters * 99) / 100])) / 1000.0,
            });

            const num_tiles: u32 = 64;
            const n_elems: usize = @as(usize, num_tiles) * 128;
            const col_off: u32 = 384;
            const buf_bytes = n_elems * @sizeOf(u16);

            const x_host = try allocator.alloc(u16, n_elems);
            defer allocator.free(x_host);
            const y_gpu = try allocator.alloc(u16, n_elems);
            defer allocator.free(y_gpu);
            const y_ref = try allocator.alloc(u16, n_elems);
            defer allocator.free(y_ref);

            for (0..n_elems) |i| {
                const f: f64 = @sin(@as(f64, @floatFromInt(i)) * 0.137) * 1.75 + @cos(@as(f64, @floatFromInt(i)) * 0.031) * 0.5;
                x_host[i] = @bitCast(@as(f16, @floatCast(f)));
            }

            const x_dev = try cli_suites.uploadSlice(device, mem_kind, std.mem.sliceAsBytes(x_host));
            defer device.freeMem(x_dev);
            const y_dev = try device.allocMem(0, buf_bytes, mem_kind);
            defer device.freeMem(y_dev);

            const fargs = abi.Hix2Fwht128Args{
                .x_va = x_dev.va,
                .y_va = y_dev.va,
                .num_tiles = num_tiles,
                .col_off = col_off,
                .seed = abi.HIX2_SEED_COL,
                .pad = 0,
            };
            try device.submitKernel(q, fwht_k, .{ (num_tiles + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&fargs), &sig);
            try device.waitSignal(q, &sig, 5_000_000_000);
            try device.copyD2H(std.mem.sliceAsBytes(y_gpu), y_dev, 0);

            cli_suites.fwht128CpuF64(x_host, y_ref, num_tiles, col_off, abi.HIX2_SEED_COL);

            var max_err: f64 = 0.0;
            var diff_bits: usize = 0;
            for (0..n_elems) |i| {
                const err = @abs(@as(f64, @floatCast(@as(f16, @bitCast(y_gpu[i])))) - @as(f64, @floatCast(@as(f16, @bitCast(y_ref[i])))));
                if (err > max_err) max_err = err;
                if (y_gpu[i] != y_ref[i]) diff_bits += 1;
            }
            try out.print("[PASS] fwht128_dpp ({d} elems, col_off={d}): max_abs_err_vs_f64={e:.3} (fp16_ulp_diff_elems={d}/{d})\n", .{
                n_elems, col_off, max_err, diff_bits, n_elems,
            });
            if (max_err > 2.0e-3) return error.VerificationFailed;

            var hi2_dump_acc = std.ArrayList(u8).empty;
            defer hi2_dump_acc.deinit(allocator);
            try cli_suites.runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "gate_up_m1", 2304, 1, 2304, 1, 0, cli.iters, &hi2_dump_acc);
            try cli_suites.runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "gate_up_m8", 2304, 8, 2304, 1, 0, @min(cli.iters, 50), &hi2_dump_acc);
            try cli_suites.runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "down_tp2_r1", 2304, 1, 1152, 2, 1, 0, &hi2_dump_acc);
            try cli_suites.runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "down_tp4_r3", 2304, 1, 1152, 4, 3, 0, &hi2_dump_acc);
        }
    }

    if (need_p1b_or_later) {
        const common_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "common_ops.hsaco");
        const glue_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_glue.hsaco");
        const attn_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_attn.hsaco");
        const moe_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_moe_ops.hsaco");

        const p1b_k = layer0.Phase1BKernels{
            .fwht_scale = fwht_scale_k_opt.?,
            .hi2_gemv = gemv_k_opt.?,
            .rms_norm = try device.getKernel(common_mod, "hix2_rms_norm_f32_to_f16"),
            .attn_res = try device.getKernel(glue_mod, "hix2_attn_res_f32"),
            .msg_gate_down = try device.getKernel(glue_mod, "hix2_msg_gate_down_f32"),
            .msg_gate_mix = try device.getKernel(glue_mod, "hix2_msg_gate_mix_f32"),
            .sconv = try device.getKernel(glue_mod, "hix2_sconv_f32"),
            .dense_gemv = try device.getKernel(common_mod, "hix2_dense_gemv_f16"),
            .kv_prep = try device.getKernel(attn_mod, "hix2_kv_prep_f16"),
            .rel_attn = try device.getKernel(attn_mod, "hix2_rel_attn_decode_f16"),
            .router = try device.getKernel(moe_mod, "hix2_moe_router_topk8_f32"),
            .swiglu = try device.getKernel(moe_mod, "hix2_softcapped_swiglu_f16"),
            .moe_accum = try device.getKernel(common_mod, "hix2_moe_weighted_accum_f32"),
        };

        if (cli.run_test_layer0) {
            var layer0_dump_acc = std.ArrayList(u8).empty;
            defer layer0_dump_acc.deinit(allocator);
            try layer0.runPhase1BSuite(allocator, io, device, q, &sig, p1b_k, mem_kind, out, &layer0_dump_acc, cli.ref_path);
        }

        if (cli.run_test_decode or cli.run_contract) {
            const pa_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_paged_attn.hsaco");
            const mega_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_megakernel.hsaco");

            const p2_k = decode.Phase2Kernels{
                .kv_prep_paged = try device.getKernel(pa_mod, "hix2_kv_prep_paged_f16"),
                .rel_attn_split = try device.getKernel(pa_mod, "hix2_rel_attn_split_paged"),
                .rel_attn_reduce = try device.getKernel(pa_mod, "hix2_rel_attn_split_reduce"),
                .decode_megakernel = try device.getKernel(mega_mod, "hix2_decode_megakernel"),
                .fwht_scale = p1b_k.fwht_scale,
                .hi2_gemv = p1b_k.hi2_gemv,
                .rms_norm = p1b_k.rms_norm,
                .attn_res = p1b_k.attn_res,
                .msg_gate_down = p1b_k.msg_gate_down,
                .msg_gate_mix = p1b_k.msg_gate_mix,
                .sconv = p1b_k.sconv,
                .dense_gemv = p1b_k.dense_gemv,
                .router = p1b_k.router,
                .swiglu = p1b_k.swiglu,
                .moe_accum = p1b_k.moe_accum,
            };

            if (cli.run_test_decode) {
                var phase2_dump_acc = std.ArrayList(u8).empty;
                defer phase2_dump_acc.deinit(allocator);
                try decode_test.runPhase2Suite(allocator, io, device, q, &sig, p2_k, mem_kind, out, &phase2_dump_acc, cli.ref_path);
            }
            if (cli.run_contract) {
                try decode_test.runContractSuite(allocator, io, device, q, &sig, p2_k, mem_kind, out);
            }
        }

        if (need_inkling2_p3) {
            var p3_k = try prefill.loadPhase3KernelsForDev(allocator, io, device, hsaco_dir, 0, false);

            if (cli.run_test_prefill) {
                var phase3_dump_acc = std.ArrayList(u8).empty;
                defer phase3_dump_acc.deinit(allocator);
                try prefill_test.runPhase3Suite(
                    allocator,
                    io,
                    device,
                    q,
                    &sig,
                    p3_k,
                    mem_kind,
                    out,
                    &phase3_dump_acc,
                    cli.ref_path,
                    cli.prefill_len,
                    cli.prefill_chunk_opt orelse 512,
                );
            }

            if (cli.test_spec) {
                const dk = try cli_suites.loadDsparkKernels(io, allocator, device, hsaco_dir);
                try dspark_test.runDsparkSuite(allocator, io, device, q, &sig, dk, p3_k, mem_kind, null, out);
            }

            const need_batched = cli.run_concurrency or cli.run_bench_decode_l3 or cli.run_bench_sched or
                cli.run_test_graphs or cli.run_bench_16k1k or cli.run_test_kv_offload or
                need_inkling2_serve or cli.run_test_real_inkling2;
            if (need_batched) {
                const bk_s = try batched_decode.loadBatchedDecodeKernelsForDev(allocator, io, device, hsaco_dir, 0, p3_k);

                if (cli.run_concurrency) {
                    try batched_decode_test.runConcurrencySuite(allocator, io, device, q, &sig, bk_s, mem_kind, out);
                }
                if (cli.run_bench_decode_l3) {
                    try batched_decode_test.benchDecodeL3MultiQuerySuite(allocator, device, q, &sig, bk_s, mem_kind, out);
                }

                const need_vis_and_engine = cli.run_bench_sched or cli.run_test_graphs or cli.run_bench_16k1k or
                    cli.run_test_kv_offload or need_inkling2_serve or cli.run_test_real_inkling2;
                if (need_vis_and_engine) {
                    const vk_s = try vision.loadVisionKernelsForDev(allocator, io, device, hsaco_dir, 0);
                    p3_k.vis_inject = vk_s.inject_embeds;
                    const dk_s = try cli_suites.loadDsparkKernels(io, allocator, device, hsaco_dir);

                    if (cli.run_test_kv_offload) {
                        try kv_offload_test.runTestKvOffload(allocator, io, device, q, &sig, hsaco_dir, p3_k, bk_s, mem_kind, out);
                    }
                    if (cli.run_bench_sched) {
                        if (cli.tp_world > 1) {
                            try continuous_batch_bench.runSchedulerBenchSuiteTp(allocator, io, device, q, hsaco_dir, topo, gpu_list, p3_k, bk_s, vk_s, mem_kind, out);
                        } else {
                            try continuous_batch_bench.runSchedulerBenchSuite(allocator, device, q, p3_k, bk_s, vk_s, mem_kind, out);
                        }
                    }
                    if (cli.run_test_graphs) {
                        try cli_graphs_bench.runGraphsTestSuite(allocator, io, device, q, &sig, hsaco_dir, topo, mem_kind, gpu_list, p3_k, bk_s, vk_s, out);
                    }
                    if (cli.run_bench_16k1k) {
                        try cli_graphs_bench.runBench16k1kSuite(allocator, io, device, q, &sig, hsaco_dir, mem_kind, p3_k, bk_s, vk_s, out);
                    }
                    if (cli.run_test_real_inkling2) {
                        const pfp = pack_file_path orelse {
                            try out.print("Error: 'hix2 test real-inkling2' requires --model <dir|repo|pack>\n", .{});
                            return error.InvalidArgs;
                        };
                        try cli_suites.runRealInkling2Suite(allocator, io, device, q, &sig, mem_kind, pfp, cli.ref_path, null, tokenizer_path, p3_k, bk_s, vk_s, dk_s, out);
                    }
                    if (need_inkling2_serve) {
                        try cli_serve.runInkling2ServeOrLoopback(.{
                            .common = makeCommonServeOpts(allocator, io, device, q, hsaco_dir, topo, mem_kind, pack_file_path, tokenizer_path, served_model_name, active_model_cfg, default_eos_id, gpu_list, cli),
                            .kv_cache_mode = cli.kv_cache_mode_opt orelse .int8_per32,
                            .moe_prefill_act = cli.moe_prefill_act orelse .int8,
                            .p3_k = p3_k,
                            .bk_s = bk_s,
                            .vk_s = vk_s,
                            .dk_s = dk_s,
                        }, out);
                    }
                }
            }
        }
    }

    if (cli.run_test_real_qwen4) {
        const pfp = pack_file_path orelse {
            try out.print("Error: 'hix2 test real-qwen4' requires --model <dir|repo|pack>\n", .{});
            return error.InvalidArgs;
        };
        if (active_model_cfg.arch != .qwen4_moe) {
            try out.print("Error: 'hix2 test real-qwen4' requires a qwen4_moe pack/checkpoint\n", .{});
            return error.InvalidArgs;
        }
        if (cli.tp_world != 1 and cli.tp_world != 2 and cli.tp_world != 4) {
            try out.print("Error: qwen4_moe supports TP=1, 2, or 4 via --gpus (got {d})\n", .{cli.tp_world});
            return error.InvalidArgs;
        }
        const q4_max_seq: u32 = @intCast(cli.max_seq_len_opt orelse @min(@as(usize, 8192), active_model_cfg.max_position_embeddings));
        const q4_chunk: u32 = @intCast(cli.prefill_chunk_opt orelse 256);
        const want_q4_df2: bool = (cli.speculator_mode == .dflash2);
        const df2_spec_path: ?[]const u8 = cli.dflash2_model_spec orelse cli.mtp_model_spec;
        if (want_q4_df2 and df2_spec_path == null) {
            try out.print("Error: --speculator dflash2 requires --dflash2-model <dir|file>\n", .{});
            return error.InvalidArgs;
        }
        const want_q4_mtp: bool = (cli.speculator_mode == .auto or cli.speculator_mode == .mtp) and
            (cli.mtp_model_spec != null or try qwen4_runner.weights.packHasMtp(allocator, pfp));
        const q4_kv_mode = cli.kv_cache_mode_opt orelse try cli_serve.resolveQwen4TestKvMode(
            allocator,
            io,
            topo,
            cli.tp_world,
            cli.gpu_mem_util,
            pfp,
            q4_max_seq,
            q4_chunk,
            want_q4_mtp,
            want_q4_df2,
            df2_spec_path,
        );
        var q4_est_t = try qwen4_runner.weights.estimateServingVramFromPackTpWithSpec(allocator, pfp, q4_max_seq, q4_chunk, 0, q4_kv_mode, cli.tp_world, want_q4_mtp);
        if (want_q4_df2) {
            try qwen4_runner.weights.addDFlash2VramEstimate(allocator, &q4_est_t, pfp, q4_max_seq, q4_chunk, cli.tp_world, df2_spec_path);
        }
        _ = cli_serve.computeMinAvailVram(io, allocator, topo, @intCast(cli.tp_world), cli.gpu_mem_util, q4_est_t.weights_bytes + q4_est_t.scratch_bytes + q4_est_t.per_slot_bytes);
        try qwen4_e2e_test.runRealQwen4SuiteTpWithSpec(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pfp, tokenizer_path, q4_max_seq, q4_chunk, .auto, q4_kv_mode, cli.tp_world, topo, gpu_list, cli.speculator_mode, cli.mtp_model_spec, df2_spec_path, out);
    }

    if (is_lfm3_serve) {
        if (cli.moe_prefill_act != null) {
            try out.print("Error: --moe-act is only supported on Inkling-2-Mini serving\n", .{});
            return error.InvalidArgs;
        }
        try cli_serve.runLfm3Serve(.{
            .common = makeCommonServeOpts(allocator, io, device, q, hsaco_dir, topo, mem_kind, pack_file_path, tokenizer_path, served_model_name, active_model_cfg, default_eos_id, gpu_list, cli),
            .sig = &sig,
        }, out);
    }

    if (is_qwen4_serve) {
        if (cli.moe_prefill_act != null) {
            try out.print("Error: --moe-act is only supported on Inkling-2-Mini serving\n", .{});
            return error.InvalidArgs;
        }
        try cli_serve.runQwen4ServeOrLoopback(.{
            .common = makeCommonServeOpts(allocator, io, device, q, hsaco_dir, topo, mem_kind, pack_file_path, tokenizer_path, served_model_name, active_model_cfg, default_eos_id, gpu_list, cli),
            .sig = &sig,
            .kv_cache_mode = cli.kv_cache_mode_opt orelse .fp16,
            .auto_kv_mode = (cli.kv_cache_mode_opt == null),
        }, out);
    }

    if (cli.run_bench_attn) {
        const pattn_b_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_prefill_attn.hsaco");
        const abk = prefill_test.AttnBenchKernels{
            .attn_tiled_fp16 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_tiled_fp16"),
            .attn_tiled_i8 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_tiled_i8"),
            .attn_l3_split_fp16 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_l3_split_fp16"),
            .attn_l3_split_i8 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_l3_split_i8"),
            .attn_l3_combine = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_l3_combine"),
        };
        try prefill_test.benchFlashAttnL3Suite(allocator, device, q, &sig, abk, mem_kind, out);
    }

    if (cli.run_vision) {
        const vk = try vision.loadVisionKernelsForDev(allocator, io, device, hsaco_dir, 0);
        try vision_test.runVisionSuite(allocator, device, q, topo, vk, mem_kind, out);
    }

    if (cli.run_test_p2p) {
        try p2p_tp.runP2pSelfTest(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list, out);
    }
    if (cli.run_test_tp) {
        try cli_suites.runTpSuite(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list, pack_file_path, out);
    }
    if (cli.run_test_hi2v5) {
        try hi2_v5_test.runTestHi2V5(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_vpage) {
        try vpage_test.runTestVPage(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_moe_offload) {
        try moe_offload_test.runTestMoeOffload(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_qwen4) {
        try qwen4_test.runTestQwen4(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_lfm3) {
        try lfm3_test.runTestLfm3Ops(allocator, io, device, q, &sig, hsaco_dir, topo, mem_kind, out);
        if (pack_file_path != null and cli.lfm3_vision_dir != null) {
            try lfm3_vision_test.runVisionGolden(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pack_file_path.?, cli.lfm3_vision_dir.?, out);
        }
        if (pack_file_path != null and cli.lfm3_video_dir != null) {
            try lfm3_vision_test.runVideoGolden(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pack_file_path.?, cli.lfm3_video_dir.?, out);
        }
        if (pack_file_path != null and cli.lfm3_speech_dir != null) {
            try lfm3_speech_test.runSpeechGolden(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pack_file_path.?, cli.lfm3_speech_dir.?, out);
        }
        if (pack_file_path != null and cli.lfm3_audio_dir != null) {
            try lfm3_audio_test.runAudioGolden(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pack_file_path.?, cli.lfm3_audio_dir.?, out);
        }
        if (pack_file_path != null and cli.golden_dir != null) {
            try lfm3_golden.runGolden(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pack_file_path.?, cli.golden_dir.?, out);
        }
    }
    if (cli.run_bench_lfm3) {
        try lfm3_bench.runBench(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pack_file_path orelse return error.InvalidArgs, @intCast(cli.prefill_len), cli.iters, cli.bench_profile, out);
    }
    if (cli.run_bench_qwen4_kernels) {
        try qwen4_kernel_bench.runBenchQwen4Kernels(allocator, io, device, q, &sig, hsaco_dir, topo, mem_kind, gpu_list, cli.iters, out);
    }
    if (cli.run_test_vektor1) {
        try vektor1_test.runSelfTests(allocator, cli.cpu_isa_opt, cli.cpu_threads, out);
    }
    if (cli.run_test_qwen4_e2e) {
        try qwen4_e2e_test.runTestQwen4E2E(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_qwen4_vision) {
        try qwen4_vision_test.runTestQwen4Vision(
            allocator,
            io,
            device,
            q,
            &sig,
            hsaco_dir,
            topo,
            mem_kind,
            cli.golden_dir,
            cli.model_spec,
            out,
        );
    }
    if (cli.run_test_qwen4_megakernel) {
        try qwen4_e2e_test.runTestQwen4Megakernel(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_qwen4_tp) {
        try qwen4_tp_test.runTestQwen4Tp(allocator, io, device, q, &sig, hsaco_dir, topo, mem_kind, gpu_list, out);
    }
    if (cli.run_test_ebpf) {
        const bpf_path = resolveAssetDir(io, null, "zig-out/ebpf/kfd_watch.bpf.o", "zig-out/ebpf/kfd_watch.bpf.o", "/opt/hix2/ebpf/kfd_watch.bpf.o", "/opt/hix2/ebpf/kfd_watch.bpf.o");
        try ebpf_monitor.runEbpfWatchdogTest(allocator, io, bpf_path, out);
    }

    const ev_after = cli_suites.readEvictedMs(io, allocator);
    const ev_delta = ev_after -| ev_before;
    if (cli.backend_kind == .cpu) {
        try out.print("[PASS] cpu_mode_complete\n", .{});
    } else if (cli.backend_kind == .kfd_aql) {
        try out.print("[{s}] kfd_evicted_ms_delta={d} ms\n", .{ if (ev_delta == 0) "PASS" else "FAIL", ev_delta });
        if (ev_delta != 0) return error.KfdEvictionDetected;
    } else {
        try out.print("[INFO] hip_runtime kfd_evicted_ms_delta={d} ms (ROCm CLR/HSA internal)\n", .{ev_delta});
    }

    _ = elf_hsaco;
}

test {
    _ = cpu_isa;
    _ = cpu_pool;
    _ = moe_expert;
    _ = cpu_hal;
    _ = vektor1_config;
    _ = vektor1_runner;
    _ = vektor1_test;
    _ = hal;
    _ = hal.aql_graph;
    _ = hip_thin;
    _ = arena;
    _ = hazards;
    _ = @import("sched/prof.zig");
    _ = vpage;
    _ = vpage_test;
    _ = kv_offload;
    _ = kv_offload_test;
    _ = @import("model/qwen4/qsa_working_set.zig");
    _ = expert_pager;
    _ = inkling2_expert_pager;
    _ = moe_offload_test;
    _ = kv_conv_pager;
    _ = radix_tree;
    _ = safetensors;
    _ = hi2;
    _ = hix2pack;
    _ = @import("loader/safetensors_dir.zig");
    _ = @import("loader/hi2_blob.zig");
    _ = hf_hub;
    _ = model_config;
    _ = model_resolver;
    _ = tokenizer;
    _ = backend_mod;
    _ = layer0;
    _ = decode;
    _ = decode_test;
    _ = prefill;
    _ = prefill_test;
    _ = dspark;
    _ = dspark_test;
    _ = batched_decode;
    _ = batched_decode_test;
    _ = vcn;
    _ = multimodal_decode;
    _ = openai_anthropic;
    _ = io_uring_http;
    _ = continuous_batch;
    _ = continuous_batch_bench;
    _ = p2p_tp;
    _ = ebpf_monitor;
    _ = vision;
    _ = vision_test;
    _ = qwen4_runner;
    _ = qwen4_test;
    _ = qwen4_e2e_test;
    _ = qwen4_vision_test;
    _ = @import("model/qwen4/vision.zig");
    _ = @import("model/qwen4/megakernel.zig");
    _ = qwen4_tp_test;
    _ = qwen4_kernel_bench;
    _ = model_pack;
    _ = pack_inkling2;
    _ = pack_inkling2_test;
    _ = @import("model/qwen4/pack.zig");
    _ = @import("model/qwen4/pack_test.zig");
    _ = @import("model/qwen4/ngram.zig");
    _ = lfm3_test;
    _ = lfm3_golden;
    _ = lfm3_vision_test;
    _ = lfm3_audio_test;
    _ = lfm3_speech_test;
    _ = @import("model/lfm3/codec.zig");
    _ = lfm3_bench;
    _ = lfm3_engine;
    _ = @import("model/lfm3/config.zig");
    _ = @import("model/lfm3/pack.zig");
    _ = @import("model/lfm3/pack_test.zig");
    _ = @import("media/aac.zig");
    _ = @import("media/h264.zig");
    _ = @import("media/mp4.zig");
    _ = @import("server/video_container.zig");
    _ = @import("server/video_group.zig");
    _ = cli_args;
    _ = cli_suites;
    _ = cli_serve;
}
