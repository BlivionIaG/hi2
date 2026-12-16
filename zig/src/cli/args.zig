const std = @import("std");
const util_mod = @import("util");
const hal = @import("../hal/hal.zig");
const cpu_isa = @import("../cpu/isa.zig");
const kv_conv_pager = @import("../model/inkling2/kv_conv_pager.zig");
const continuous_batch = @import("../model/inkling2/engine.zig");
const spec = @import("../spec/spec.zig");
const prof_mod = @import("../sched/prof.zig");
const live_autotune = @import("../gpu/live_autotune.zig");
const ppl = @import("../model/lfm3/ppl.zig");
const cli_quality = @import("quality.zig");

pub const Command = enum {
    help,
    serve,
    pack,
    @"test",
    bench,
    quality,
};

pub const CliConfig = struct {
    command: Command = .help,
    show_help: bool = false,

    // Hardware / runtime
    backend_kind: hal.BackendKind = .kfd_aql,
    cpu_isa_opt: ?cpu_isa.CpuIsa = null,
    cpu_threads: usize = 0,
    gpu_arch_opt: ?[]const u8 = null,
    gpus_csv: ?[]const u8 = null,
    gpu_idx: u32 = 0,
    tp_world: u32 = 1,
    hsaco_dir_opt: ?[]const u8 = null,

    // Unified model & HF Hub
    model_spec: ?[]const u8 = null,
    revision_opt: ?[]const u8 = null,
    cache_dir_opt: ?[]const u8 = null,
    hf_token_opt: ?[]const u8 = null,
    offline_mode: bool = false,
    prune_safetensors: bool = false,
    served_model_name_opt: ?[]const u8 = null,
    tokenizer_path: ?[]const u8 = null,

    // Pack
    pack_model_dir: ?[]const u8 = null,
    pack_out_path: ?[]const u8 = null,

    // Quality gate
    quality_base_path: ?[]const u8 = null,
    quality_quant_path: ?[]const u8 = null,
    quality_text_path: ?[]const u8 = null,
    quality_max_tokens_opt: ?usize = null,
    quality_out_path: ?[]const u8 = null,
    quality_target_bpw: ppl.TargetBpw = .bpw_3_0,
    quality_activation: ppl.Activation = .a16,
    quality_gate_tier: ppl.GateTier = .production,
    quality_bootstrap: usize = 1000,
    quality_min_tokens: usize = 50000,

    // Serve & memory budget
    serve_host: []const u8 = "0.0.0.0",
    serve_port: u16 = 8000,
    max_seq_len_opt: ?usize = null,
    max_active_seqs: usize = continuous_batch.DEFAULT_MAX_ACTIVE_SEQS,
    kv_cache_mode_opt: ?kv_conv_pager.KvCacheMode = null,
    moe_prefill_act: ?continuous_batch.MoePrefillAct = null,
    gpu_mem_util: f64 = 0.90,
    ram_budget_mb: usize = 0,
    kv_resident_tokens: u32 = 0,
    kv_host_tokens: usize = 0,
    spill_dir: ?[]const u8 = null,
    speculator_mode: spec.SpeculatorMode = .auto,
    mtp_model_spec: ?[]const u8 = null,
    dflash2_model_spec: ?[]const u8 = null,
    prof_mode: prof_mod.ProfMode = .off,
    // Opt-in default (.off) guarantees zero allocation, disk I/O, or probe overhead
    // unless enabled via --autotune <calibrate|bandit> or HIX2_AUTOTUNE.
    autotune_mode: live_autotune.AutotuneMode = .off,
    tune_cache_dir: ?[]const u8 = null,

    // Test & bench suites
    run_smoke: bool = false,
    run_test_layer0: bool = false,
    run_test_decode: bool = false,
    run_contract: bool = false,
    run_test_prefill: bool = false,
    run_concurrency: bool = false,
    test_spec: bool = false,
    run_vision: bool = false,
    run_test_loader: bool = false,
    run_test_hf: bool = false,
    test_hf_repo: ?[]const u8 = null,
    run_test_server: bool = false,
    run_test_graphs: bool = false,
    run_test_p2p: bool = false,
    run_test_tp: bool = false,
    run_test_ebpf: bool = false,
    run_test_vpage: bool = false,
    run_test_kv_offload: bool = false,
    run_test_moe_offload: bool = false,
    run_test_hi2v5: bool = false,
    run_test_real_inkling2: bool = false,
    run_test_real_qwen4: bool = false,
    run_test_qwen4: bool = false,
    run_test_qwen4_e2e: bool = false,
    run_test_qwen4_vision: bool = false,
    run_test_qwen4_megakernel: bool = false,
    run_test_qwen4_tp: bool = false,
    run_test_lfm3: bool = false,
    run_test_vektor1: bool = false,

    run_bench_attn: bool = false,
    run_bench_decode_l3: bool = false,
    run_bench_sched: bool = false,
    run_bench_16k1k: bool = false,
    run_bench_lfm3: bool = false,
    run_bench_qwen4_kernels: bool = false,
    bench_profile: bool = false,

    // Test / bench parameters
    iters: u32 = 200,
    ref_path: ?[]const u8 = null,
    prefill_len: usize = 16384,
    prefill_chunk_opt: ?usize = null,
    golden_dir: ?[]const u8 = null,
    lfm3_vision_dir: ?[]const u8 = null,
    lfm3_video_dir: ?[]const u8 = null,
    lfm3_audio_dir: ?[]const u8 = null,
    lfm3_speech_dir: ?[]const u8 = null,

    pub fn isServe(self: *const CliConfig) bool {
        return self.command == .serve;
    }

    pub fn qualityOptions(self: *const CliConfig) ppl.Options {
        return .{
            .target_bpw = self.quality_target_bpw,
            .activation = self.quality_activation,
            .gate_tier = self.quality_gate_tier,
            .bootstrap_samples = self.quality_bootstrap,
            .min_tokens = self.quality_min_tokens,
        };
    }

    pub fn hasAnyTestSuite(self: *const CliConfig) bool {
        return self.run_smoke or self.run_test_layer0 or self.run_test_decode or
            self.run_contract or self.run_test_prefill or self.run_concurrency or
            self.test_spec or self.run_vision or self.run_test_loader or
            self.run_test_hf or self.run_test_server or self.run_test_graphs or
            self.run_test_p2p or self.run_test_tp or self.run_test_ebpf or
            self.run_test_vpage or self.run_test_kv_offload or self.run_test_moe_offload or
            self.run_test_hi2v5 or self.run_test_real_inkling2 or self.run_test_real_qwen4 or
            self.run_test_qwen4 or self.run_test_qwen4_e2e or self.run_test_qwen4_vision or
            self.run_test_qwen4_megakernel or self.run_test_qwen4_tp or
            self.run_test_lfm3 or self.run_test_vektor1;
    }

    pub fn hasAnyBenchSuite(self: *const CliConfig) bool {
        return self.run_bench_attn or self.run_bench_decode_l3 or
            self.run_bench_sched or self.run_bench_16k1k or self.run_bench_lfm3 or
            self.run_bench_qwen4_kernels;
    }

    pub fn hasGpuAction(self: *const CliConfig) bool {
        return self.command == .serve or self.command == .quality or self.run_smoke or self.run_test_layer0 or
            self.run_test_decode or self.run_contract or self.run_test_prefill or
            self.run_concurrency or self.test_spec or self.run_vision or
            self.run_test_server or self.run_test_graphs or self.run_test_p2p or
            self.run_test_tp or self.run_test_ebpf or self.run_test_vpage or
            self.run_test_kv_offload or self.run_test_moe_offload or
            self.run_test_hi2v5 or self.run_test_real_inkling2 or self.run_test_real_qwen4 or
            self.run_test_qwen4 or self.run_test_qwen4_e2e or self.run_test_qwen4_vision or
            self.run_test_qwen4_megakernel or self.run_test_qwen4_tp or
            self.run_test_lfm3 or self.hasAnyBenchSuite();
    }

    pub fn shouldResolveModel(self: *const CliConfig) bool {
        if (self.model_spec == null) return false;
        return self.command == .serve or self.run_test_server or
            self.run_test_real_inkling2 or self.run_test_real_qwen4 or
            self.run_test_tp or self.run_test_lfm3 or self.run_bench_lfm3;
    }
};

fn parseBackendKind(s: []const u8) !hal.BackendKind {
    if (std.mem.eql(u8, s, "kfd")) return .kfd_aql;
    if (std.mem.eql(u8, s, "hip")) return .hip_thin;
    if (std.mem.eql(u8, s, "cpu")) return .cpu;
    return error.InvalidArgs;
}

fn parseKvCacheMode(s: []const u8) !?kv_conv_pager.KvCacheMode {
    if (std.mem.eql(u8, s, "auto")) return null;
    if (std.mem.eql(u8, s, "fp16")) return .fp16;
    if (std.mem.eql(u8, s, "int8")) return .int8_per32;
    return error.InvalidArgs;
}

fn parseMoeAct(s: []const u8) !continuous_batch.MoePrefillAct {
    if (std.mem.eql(u8, s, "a8") or std.mem.eql(u8, s, "int8")) return .int8;
    if (std.mem.eql(u8, s, "a16") or std.mem.eql(u8, s, "fp16")) return .fp16;
    return error.InvalidArgs;
}

fn parseIntRange(comptime T: type, s: []const u8, min_v: T, max_v: T) !T {
    const parsed = std.fmt.parseInt(T, s, 10) catch return error.InvalidArgs;
    if (parsed < min_v or parsed > max_v) return error.InvalidArgs;
    return parsed;
}

fn parseFloatRange(s: []const u8, min_v: f64, max_v: f64) !f64 {
    const parsed = std.fmt.parseFloat(f64, s) catch return error.InvalidArgs;
    if (!std.math.isFinite(parsed) or parsed < min_v or parsed > max_v) return error.InvalidArgs;
    return parsed;
}

pub const FlagEq = struct {
    flag: []const u8,
    eq_val: ?[]const u8,
};

pub fn splitFlagEq(arg: []const u8) FlagEq {
    if (std.mem.startsWith(u8, arg, "--")) {
        if (std.mem.indexOfScalar(u8, arg, '=')) |idx| {
            return .{ .flag = arg[0..idx], .eq_val = arg[idx + 1 ..] };
        }
    }
    return .{ .flag = arg, .eq_val = null };
}

pub const AutotuneCliOpts = struct {
    // Opt-in default (.off) guarantees zero allocation, disk I/O, or probe overhead
    // unless enabled via --autotune <calibrate|bandit> or HIX2_AUTOTUNE.
    autotune_mode: live_autotune.AutotuneMode = .off,
    tune_cache_dir: ?[]const u8 = null,
};

pub const AUTOTUNE_HELP_LINES: []const u8 =
    \\  --autotune <off|calibrate|bandit> Opt-in pre-compiled variant autotuner (env: HIX2_AUTOTUNE, default: off)
    \\  --tune-cache-dir <path>           Autotune SKU JSON cache directory (env: HIX2_TUNE_CACHE_DIR, default: ~/.cache/hix2)
    \\
;

fn isKnownOption(s: []const u8) bool {
    const sp = splitFlagEq(s);
    const known = [_][]const u8{
        "-h",                       "--help",              "--model",
        "--revision",               "--cache-dir",         "--hf-token",
        "--offline",                "--tokenizer",         "--gpus",
        "--arch",                   "--backend",           "--cpu-isa",
        "--cpu-threads",            "--hsaco-dir",         "--host",
        "--port",                   "--served-model-name", "--max-seq-len",
        "--max-active-seqs",        "--kv-cache",          "--moe-act",
        "--kv-resident",            "--kv-host-tokens",
        "--gpu-memory-utilization", "--ram-budget-mb",     "--spill-dir",
        "--speculator",             "--mtp-model",         "--dflash2-model",     "--prune-safetensors",
        "--iters",                  "--ref",               "--prefill-len",
        "--prefill-chunk",          "--golden-dir",        "--vision-golden-dir",
        "--video-golden-dir",       "--audio-golden-dir",  "--speech-golden-dir",
        "--profile",                "--autotune",          "--tune-cache-dir",
        "--base",                   "--quant",             "--text",
        "--max-tokens",             "--out",
        "--target-bpw",             "--activation",        "--gate-tier",
        "--bootstrap",              "--min-tokens",
    };
    for (known) |opt| {
        if (std.mem.eql(u8, sp.flag, opt)) return true;
    }
    return false;
}

pub fn takeOptionValue(opt: []const u8, eq_val: ?[]const u8, arg_it: anytype, out: anytype) ![]const u8 {
    if (eq_val) |v| return v;
    const val = arg_it.next() orelse {
        try out.print("Error: missing value for {s}\n", .{opt});
        return error.InvalidArgs;
    };
    if (isKnownOption(val)) {
        try out.print("Error: missing value for {s} (got option '{s}'; use {s}=<value> for dash-prefixed values)\n", .{ opt, splitFlagEq(val).flag, opt });
        return error.InvalidArgs;
    }
    return val;
}

pub fn parseAutotuneServeFlag(opts: *AutotuneCliOpts, arg: []const u8, arg_it: anytype, out: anytype) !bool {
    const sp = splitFlagEq(arg);
    if (std.mem.eql(u8, sp.flag, "--autotune")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        opts.autotune_mode = live_autotune.parseMode(raw) orelse {
            try out.print("Error: unknown --autotune '{s}' (expected off, calibrate, or bandit)\n", .{raw});
            return error.InvalidArgs;
        };
        return true;
    }
    if (std.mem.eql(u8, sp.flag, "--tune-cache-dir")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        if (raw.len == 0) {
            try out.print("Error: --tune-cache-dir requires a non-empty path\n", .{});
            return error.InvalidArgs;
        }
        opts.tune_cache_dir = raw;
        return true;
    }
    return false;
}

pub fn parseAutotuneServeArgs(argv: []const []const u8, out: anytype) !AutotuneCliOpts {
    var opts = AutotuneCliOpts{};
    var it = SliceArgIter{ .items = argv };
    while (it.next()) |arg| {
        if (try parseAutotuneServeFlag(&opts, arg, &it, out)) continue;
    }
    return opts;
}

/// Apply the 6 minimal runtime env vars (`CLI flags override env`).
/// HuggingFace Hub standard vars (`HF_HOME`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`,
/// `HF_ENDPOINT`) are read by `hf_hub.zig`.
pub fn applyEnv(c: *CliConfig, em: anytype) !void {
    if (util_mod.env.getModel(em)) |v| c.model_spec = v;
    if (util_mod.env.getHost(em)) |v| c.serve_host = v;
    if (try util_mod.env.getPort(em)) |v| c.serve_port = v;
    if (util_mod.env.getGpus(em)) |v| c.gpus_csv = v;
    if (util_mod.env.getHsacoDir(em)) |v| c.hsaco_dir_opt = v;
    if (util_mod.env.isHfHubOffline(em)) c.offline_mode = true;
}

fn isTestSuiteName(s: []const u8) bool {
    const suites = [_][]const u8{
        "smoke",            "layer0",      "decode",    "contract",
        "prefill",          "concurrency", "spec",      "vision",
        "loader",           "hf",          "server",    "graphs",
        "p2p",              "tp",          "ebpf",      "vpage",
        "kv-offload",       "moe-offload", "hi2v5",     "real-inkling2",
        "real-qwen4",       "qwen4",       "qwen4-e2e", "qwen4-vision",
        "qwen4-megakernel", "qwen4-tp",    "lfm3",      "vektor1",
    };
    for (suites) |name| {
        if (std.mem.eql(u8, s, name)) return true;
    }
    return false;
}

fn applyTestSuite(c: *CliConfig, name: []const u8) bool {
    if (std.mem.eql(u8, name, "smoke")) {
        c.run_smoke = true;
    } else if (std.mem.eql(u8, name, "layer0")) {
        c.run_test_layer0 = true;
    } else if (std.mem.eql(u8, name, "decode")) {
        c.run_test_decode = true;
    } else if (std.mem.eql(u8, name, "contract")) {
        c.run_contract = true;
    } else if (std.mem.eql(u8, name, "prefill")) {
        c.run_test_prefill = true;
    } else if (std.mem.eql(u8, name, "concurrency")) {
        c.run_concurrency = true;
    } else if (std.mem.eql(u8, name, "spec")) {
        c.test_spec = true;
    } else if (std.mem.eql(u8, name, "vision")) {
        c.run_vision = true;
    } else if (std.mem.eql(u8, name, "loader")) {
        c.run_test_loader = true;
    } else if (std.mem.eql(u8, name, "hf")) {
        c.run_test_hf = true;
    } else if (std.mem.eql(u8, name, "server")) {
        c.run_test_server = true;
    } else if (std.mem.eql(u8, name, "graphs")) {
        c.run_test_graphs = true;
    } else if (std.mem.eql(u8, name, "p2p")) {
        c.run_test_p2p = true;
    } else if (std.mem.eql(u8, name, "tp")) {
        c.run_test_tp = true;
    } else if (std.mem.eql(u8, name, "ebpf")) {
        c.run_test_ebpf = true;
    } else if (std.mem.eql(u8, name, "vpage")) {
        c.run_test_vpage = true;
    } else if (std.mem.eql(u8, name, "kv-offload")) {
        c.run_test_kv_offload = true;
    } else if (std.mem.eql(u8, name, "moe-offload")) {
        c.run_test_moe_offload = true;
    } else if (std.mem.eql(u8, name, "hi2v5")) {
        c.run_test_hi2v5 = true;
    } else if (std.mem.eql(u8, name, "real-inkling2")) {
        c.run_test_real_inkling2 = true;
    } else if (std.mem.eql(u8, name, "real-qwen4")) {
        c.run_test_real_qwen4 = true;
    } else if (std.mem.eql(u8, name, "qwen4")) {
        c.run_test_qwen4 = true;
    } else if (std.mem.eql(u8, name, "qwen4-e2e")) {
        c.run_test_qwen4_e2e = true;
    } else if (std.mem.eql(u8, name, "qwen4-vision")) {
        c.run_test_qwen4_vision = true;
    } else if (std.mem.eql(u8, name, "qwen4-megakernel")) {
        c.run_test_qwen4_megakernel = true;
    } else if (std.mem.eql(u8, name, "qwen4-tp")) {
        c.run_test_qwen4_tp = true;
    } else if (std.mem.eql(u8, name, "lfm3")) {
        c.run_test_lfm3 = true;
    } else if (std.mem.eql(u8, name, "vektor1")) {
        c.run_test_vektor1 = true;
    } else {
        return false;
    }
    return true;
}

fn applyBenchSuite(c: *CliConfig, name: []const u8) bool {
    if (std.mem.eql(u8, name, "attn")) {
        c.run_bench_attn = true;
    } else if (std.mem.eql(u8, name, "decode-l3")) {
        c.run_bench_decode_l3 = true;
    } else if (std.mem.eql(u8, name, "sched")) {
        c.run_bench_sched = true;
    } else if (std.mem.eql(u8, name, "16k1k")) {
        c.run_bench_16k1k = true;
    } else if (std.mem.eql(u8, name, "lfm3")) {
        c.run_bench_lfm3 = true;
    } else if (std.mem.eql(u8, name, "qwen4-kernels")) {
        c.run_bench_qwen4_kernels = true;
    } else {
        return false;
    }
    return true;
}

fn parseCommandToken(s: []const u8) ?Command {
    if (std.mem.eql(u8, s, "serve")) return .serve;
    if (std.mem.eql(u8, s, "pack")) return .pack;
    if (std.mem.eql(u8, s, "test")) return .@"test";
    if (std.mem.eql(u8, s, "bench")) return .bench;
    if (std.mem.eql(u8, s, "quality")) return .quality;
    return null;
}

fn parseCommonOption(c: *CliConfig, arg: []const u8, arg_it: anytype, cli_model_seen: *bool, out: anytype) !bool {
    const sp = splitFlagEq(arg);
    if (std.mem.eql(u8, sp.flag, "--model")) {
        c.model_spec = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        cli_model_seen.* = true;
    } else if (std.mem.eql(u8, sp.flag, "--revision")) {
        c.revision_opt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--cache-dir")) {
        c.cache_dir_opt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--hf-token")) {
        c.hf_token_opt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--offline")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.offline_mode = true;
    } else if (std.mem.eql(u8, sp.flag, "--tokenizer")) {
        c.tokenizer_path = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--gpus")) {
        c.gpus_csv = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--arch")) {
        c.gpu_arch_opt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--backend")) {
        c.backend_kind = try parseBackendKind(try takeOptionValue(sp.flag, sp.eq_val, arg_it, out));
    } else if (std.mem.eql(u8, sp.flag, "--cpu-isa")) {
        const raw_isa = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.cpu_isa_opt = cpu_isa.parseCpuIsa(raw_isa) catch {
            try out.print("Error: unknown --cpu-isa '{s}' (expected auto, scalar, avx2, or avx512)\n", .{raw_isa});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--cpu-threads")) {
        const raw_thr = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.cpu_threads = std.fmt.parseInt(usize, raw_thr, 10) catch return error.InvalidArgs;
    } else if (std.mem.eql(u8, sp.flag, "--hsaco-dir")) {
        c.hsaco_dir_opt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else {
        return false;
    }
    return true;
}

fn parseServeOption(c: *CliConfig, arg: []const u8, arg_it: anytype, out: anytype) !bool {
    const sp = splitFlagEq(arg);
    if (std.mem.eql(u8, sp.flag, "--host")) {
        c.serve_host = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--port")) {
        const raw_port = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.serve_port = std.fmt.parseInt(u16, raw_port, 10) catch return error.InvalidArgs;
    } else if (std.mem.eql(u8, sp.flag, "--served-model-name")) {
        c.served_model_name_opt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--max-seq-len")) {
        c.max_seq_len_opt = try parseIntRange(usize, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 128, std.math.maxInt(usize));
    } else if (std.mem.eql(u8, sp.flag, "--max-active-seqs")) {
        c.max_active_seqs = try parseIntRange(usize, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 1, continuous_batch.MAX_ACTIVE_SEQS_LIMIT);
    } else if (std.mem.eql(u8, sp.flag, "--kv-cache")) {
        const kv = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.kv_cache_mode_opt = parseKvCacheMode(kv) catch {
            try out.print("Error: unknown --kv-cache '{s}' (expected auto, fp16, or int8)\n", .{kv});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--moe-act")) {
        const ma = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.moe_prefill_act = parseMoeAct(ma) catch {
            try out.print("Error: unknown --moe-act '{s}' (expected a8 or a16)\n", .{ma});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--gpu-memory-utilization")) {
        c.gpu_mem_util = try parseFloatRange(try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 0.10, 0.98);
    } else if (std.mem.eql(u8, sp.flag, "--kv-resident")) {
        const raw_kr = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.kv_resident_tokens = std.fmt.parseInt(u32, raw_kr, 10) catch return error.InvalidArgs;
    } else if (std.mem.eql(u8, sp.flag, "--kv-host-tokens")) {
        const raw_kh = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.kv_host_tokens = std.fmt.parseInt(usize, raw_kh, 10) catch return error.InvalidArgs;
    } else if (std.mem.eql(u8, sp.flag, "--ram-budget-mb")) {
        const raw_ram = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.ram_budget_mb = std.fmt.parseInt(usize, raw_ram, 10) catch return error.InvalidArgs;
    } else if (std.mem.eql(u8, sp.flag, "--spill-dir")) {
        c.spill_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--speculator")) {
        const sm_s = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.speculator_mode = spec.parseSpeculatorMode(sm_s) catch {
            try out.print("Error: unknown --speculator '{s}' (expected auto, mtp, dflash2, dspark, or none)\n", .{sm_s});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--mtp-model")) {
        c.mtp_model_spec = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--dflash2-model")) {
        c.dflash2_model_spec = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--profile")) {
        const pm_s = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.prof_mode = prof_mod.parseProfModeStr(pm_s) orelse {
            try out.print("Error: unknown --profile '{s}' (expected off, step, phase, or full)\n", .{pm_s});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--prune-safetensors")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.prune_safetensors = true;
    } else {
        var at_opts = AutotuneCliOpts{
            .autotune_mode = c.autotune_mode,
            .tune_cache_dir = c.tune_cache_dir,
        };
        if (try parseAutotuneServeFlag(&at_opts, arg, arg_it, out)) {
            c.autotune_mode = at_opts.autotune_mode;
            c.tune_cache_dir = at_opts.tune_cache_dir;
            return true;
        }
        return false;
    }
    return true;
}

fn parseQualityOption(c: *CliConfig, arg: []const u8, arg_it: anytype, out: anytype) !bool {
    const sp = splitFlagEq(arg);
    if (std.mem.eql(u8, sp.flag, "--base")) {
        c.quality_base_path = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--quant")) {
        c.quality_quant_path = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--text")) {
        c.quality_text_path = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--max-tokens")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        const parsed = std.fmt.parseInt(usize, raw, 10) catch {
            try out.print("Error: invalid --max-tokens '{s}' (expected integer >= 2)\n", .{raw});
            return error.InvalidArgs;
        };
        if (parsed < 2) {
            try out.print("Error: --max-tokens must be >= 2 (got {d})\n", .{parsed});
            return error.InvalidArgs;
        }
        c.quality_max_tokens_opt = parsed;
    } else if (std.mem.eql(u8, sp.flag, "--out")) {
        const path = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        if (path.len == 0) {
            try out.print("Error: --out requires a non-empty path\n", .{});
            return error.InvalidArgs;
        }
        c.quality_out_path = path;
    } else if (std.mem.eql(u8, sp.flag, "--target-bpw")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.quality_target_bpw = ppl.TargetBpw.parse(raw) catch {
            try out.print("Error: unknown --target-bpw '{s}' (expected 2.75 or 3.0)\n", .{raw});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--activation")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.quality_activation = ppl.Activation.parse(raw) catch {
            try out.print("Error: unknown --activation '{s}' (expected a16 or a8)\n", .{raw});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--gate-tier")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.quality_gate_tier = ppl.GateTier.parse(raw) catch {
            try out.print("Error: unknown --gate-tier '{s}' (expected production or near)\n", .{raw});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--bootstrap")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        const parsed = std.fmt.parseInt(usize, raw, 10) catch {
            try out.print("Error: invalid --bootstrap '{s}' (expected integer 1..1000000)\n", .{raw});
            return error.InvalidArgs;
        };
        if (parsed < 1 or parsed > 1_000_000) {
            try out.print("Error: --bootstrap must be in 1..1000000 (got {d})\n", .{parsed});
            return error.InvalidArgs;
        }
        c.quality_bootstrap = parsed;
    } else if (std.mem.eql(u8, sp.flag, "--min-tokens")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        const parsed = std.fmt.parseInt(usize, raw, 10) catch {
            try out.print("Error: invalid --min-tokens '{s}' (expected integer >= 1)\n", .{raw});
            return error.InvalidArgs;
        };
        if (parsed < 1) {
            try out.print("Error: --min-tokens must be >= 1 (got {d})\n", .{parsed});
            return error.InvalidArgs;
        }
        c.quality_min_tokens = parsed;
    } else {
        return false;
    }
    return true;
}

pub fn applyArgs(c: *CliConfig, arg_it: anytype, out: anytype) !void {
    const first = arg_it.next() orelse {
        c.command = .help;
        c.show_help = true;
        return;
    };

    if (std.mem.eql(u8, first, "--help") or std.mem.eql(u8, first, "-h") or std.mem.eql(u8, first, "help")) {
        if (arg_it.next()) |sub| {
            c.command = parseCommandToken(sub) orelse .help;
        } else {
            c.command = .help;
        }
        c.show_help = true;
        return;
    }

    c.command = parseCommandToken(first) orelse {
        try out.print("Unknown command: '{s}' (expected serve, pack, test, bench, or quality; use --help)\n", .{first});
        return error.InvalidArgs;
    };

    var cli_model_seen = false;
    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            c.show_help = true;
            return;
        }

        switch (c.command) {
            .help => unreachable,
            .pack => {
                if (std.mem.eql(u8, arg, "--prune-safetensors")) {
                    c.prune_safetensors = true;
                } else if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown pack option: {s} (use hix2 pack --help)\n", .{arg});
                    return error.InvalidArgs;
                } else if (c.pack_model_dir == null) {
                    c.pack_model_dir = arg;
                } else if (c.pack_out_path == null) {
                    c.pack_out_path = arg;
                } else {
                    try out.print("Unexpected pack argument: {s}\n", .{arg});
                    return error.InvalidArgs;
                }
            },
            .serve => {
                if (try parseCommonOption(c, arg, arg_it, &cli_model_seen, out)) continue;
                if (try parseServeOption(c, arg, arg_it, out)) continue;
                if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown serve option: {s} (use hix2 serve --help)\n", .{arg});
                    return error.InvalidArgs;
                }
                if (!cli_model_seen) {
                    c.model_spec = arg;
                    cli_model_seen = true;
                } else {
                    try out.print("Unexpected positional argument for serve: {s}\n", .{arg});
                    return error.InvalidArgs;
                }
            },
            .@"test" => {
                if (try parseCommonOption(c, arg, arg_it, &cli_model_seen, out)) continue;
                if (try parseServeOption(c, arg, arg_it, out)) continue;
                const sp = splitFlagEq(arg);
                if (std.mem.eql(u8, sp.flag, "--iters")) {
                    c.iters = std.fmt.parseInt(u32, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 10) catch return error.InvalidArgs;
                } else if (std.mem.eql(u8, sp.flag, "--ref")) {
                    c.ref_path = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--prefill-len")) {
                    c.prefill_len = std.fmt.parseInt(usize, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 10) catch return error.InvalidArgs;
                } else if (std.mem.eql(u8, sp.flag, "--prefill-chunk")) {
                    c.prefill_chunk_opt = try parseIntRange(usize, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 32, 2048);
                } else if (std.mem.eql(u8, sp.flag, "--golden-dir")) {
                    c.golden_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--vision-golden-dir")) {
                    c.lfm3_vision_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--video-golden-dir")) {
                    c.lfm3_video_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--audio-golden-dir")) {
                    c.lfm3_audio_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--speech-golden-dir")) {
                    c.lfm3_speech_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown test option: {s} (use hix2 test --help)\n", .{arg});
                    return error.InvalidArgs;
                } else if (applyTestSuite(c, arg)) {
                    if (std.mem.eql(u8, arg, "hf")) {
                        var look = arg_it.*;
                        if (look.next()) |peek| {
                            if (!std.mem.startsWith(u8, peek, "-") and !isTestSuiteName(peek)) {
                                _ = arg_it.next();
                                c.test_hf_repo = peek;
                            }
                        }
                    }
                } else {
                    try out.print("Unknown test suite: '{s}' (use hix2 test --help)\n", .{arg});
                    return error.InvalidArgs;
                }
            },
            .bench => {
                if (try parseCommonOption(c, arg, arg_it, &cli_model_seen, out)) continue;
                const sp = splitFlagEq(arg);
                if (std.mem.eql(u8, sp.flag, "--iters")) {
                    c.iters = std.fmt.parseInt(u32, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 10) catch return error.InvalidArgs;
                } else if (std.mem.eql(u8, sp.flag, "--prefill-len")) {
                    c.prefill_len = std.fmt.parseInt(usize, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 10) catch return error.InvalidArgs;
                } else if (std.mem.eql(u8, sp.flag, "--profile")) {
                    if (sp.eq_val != null) return error.InvalidArgs;
                    c.bench_profile = true;
                } else if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown bench option: {s} (use hix2 bench --help)\n", .{arg});
                    return error.InvalidArgs;
                } else if (!applyBenchSuite(c, arg)) {
                    try out.print("Unknown bench suite: '{s}' (use hix2 bench --help)\n", .{arg});
                    return error.InvalidArgs;
                }
            },
            .quality => {
                if (try parseCommonOption(c, arg, arg_it, &cli_model_seen, out)) continue;
                if (try parseQualityOption(c, arg, arg_it, out)) continue;
                if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown quality option: {s} (use hix2 quality --help)\n", .{arg});
                    return error.InvalidArgs;
                }
                try out.print("Unexpected positional argument for quality: {s}\n", .{arg});
                return error.InvalidArgs;
            },
        }
    }

    switch (c.command) {
        .help, .serve => {},
        .pack => {
            if (c.pack_model_dir == null) {
                try out.print("Error: 'hix2 pack' requires <model-dir> (use hix2 pack --help)\n", .{});
                return error.InvalidArgs;
            }
        },
        .quality => {
            if (c.quality_base_path == null or c.quality_base_path.?.len == 0) {
                try out.print("Error: 'hix2 quality' requires --base <base.hix2pack> (use hix2 quality --help)\n", .{});
                return error.InvalidArgs;
            }
            if (c.quality_quant_path == null or c.quality_quant_path.?.len == 0) {
                try out.print("Error: 'hix2 quality' requires --quant <quant.hix2pack> (use hix2 quality --help)\n", .{});
                return error.InvalidArgs;
            }
            if (c.tokenizer_path == null or c.tokenizer_path.?.len == 0) {
                try out.print("Error: 'hix2 quality' requires --tokenizer <tokenizer.json> (use hix2 quality --help)\n", .{});
                return error.InvalidArgs;
            }
            if (c.quality_text_path == null or c.quality_text_path.?.len == 0) {
                try out.print("Error: 'hix2 quality' requires --text <corpus.txt> (use hix2 quality --help)\n", .{});
                return error.InvalidArgs;
            }
            if (c.gpus_csv == null or c.gpus_csv.?.len == 0) {
                try out.print("Error: 'hix2 quality' requires --gpus <N> (use hix2 quality --help)\n", .{});
                return error.InvalidArgs;
            }
            cli_quality.setOptions(c.qualityOptions());
        },
        .@"test" => {
            if (!c.hasAnyTestSuite()) {
                try out.print("Error: 'hix2 test' requires at least one suite (use hix2 test --help)\n", .{});
                return error.InvalidArgs;
            }
        },
        .bench => {
            if (!c.hasAnyBenchSuite()) {
                try out.print("Error: 'hix2 bench' requires at least one suite (use hix2 bench --help)\n", .{});
                return error.InvalidArgs;
            }
        },
    }
}

pub fn printUsage(cmd: Command, out: anytype) !void {
    switch (cmd) {
        .help => try out.print(
            \\hix2 — Zero-ROCm Bare-Metal RDNA2/RDNA3 Inference Engine
            \\
            \\Usage:
            \\  hix2 serve [<model>] [options]       Start OpenAI + Anthropic io_uring HTTP/SSE server
            \\  hix2 pack <model-dir> [out.hix2pack] Repack safetensors dir into 128 B-aligned .hix2pack
            \\  hix2 test <suite...> [options]       Run validation & parity suites
            \\  hix2 bench <suite...> [options]      Run throughput & latency benchmarks
            \\  hix2 quality --base B --quant Q --tokenizer T --text C --gpus N
            \\                                       Run LFM3 PPL/KL/top-1 quality gate
            \\
            \\Run 'hix2 <command> --help' for command-specific options.
            \\Environment variables: HIX2_MODEL, HIX2_HOST, HIX2_PORT, HIX2_GPUS, HIX2_HSACO_DIR, HF_HUB_OFFLINE, HF_HOME, HF_TOKEN, HF_ENDPOINT.
            \\
        , .{}),
        .serve => try out.print(
            \\Usage: hix2 serve [<model>] [options]
            \\
            \\Model & Hub:
            \\  --model <org/repo|dir|pack>       HF repo, local dir, or .hix2pack (env: HIX2_MODEL)
            \\  --revision <rev>                  HF branch/tag/commit (default: main)
            \\  --cache-dir <dir>                 HF cache root (env: HF_HOME, default: ~/.cache/huggingface)
            \\  --hf-token <token>                HF auth token (env: HF_TOKEN / HUGGING_FACE_HUB_TOKEN)
            \\  --offline                         Use only cached HF snapshot (env: HF_HUB_OFFLINE=1)
            \\  --prune-safetensors               Delete *.safetensors after verified pack
            \\  --served-model-name <name>        Override model id in /v1/models
            \\  --tokenizer <path>                Override tokenizer.json path
            \\
            \\Hardware & Server:
            \\  --host <ip>                       Listen IP (env: HIX2_HOST, default: 0.0.0.0)
            \\  --port <port>                     Listen port (env: HIX2_PORT, default: 8000)
            \\  --gpus <id|id,id,...>             GPU index or comma-separated TP GPUs (env: HIX2_GPUS, default: 0)
            \\  --arch <gfx...>                   Restrict runtime GPU arch selection
            \\  --backend <kfd|hip|cpu>           HAL backend (default: kfd)
            \\  --cpu-isa <auto|scalar|avx2|avx512> CPU SIMD ISA (default: auto)
            \\  --cpu-threads <n>                 CPU worker threads, 0=auto (default: 0)
            \\  --hsaco-dir <dir>                 Override .hsaco directory (env: HIX2_HSACO_DIR)
            \\
            \\Memory & Capacity (all optimization paths auto-selected):
            \\  --max-seq-len <n>                 Max KV context (default: model max auto-fit to VRAM)
            \\  --max-active-seqs <1..64>         Max concurrent scheduler slots (default: 8)
            \\  --kv-cache <auto|fp16|int8>       KV cache precision (default: auto)
            \\  --moe-act <a8|a16>                MoE prefill activation precision for Inkling2 (default: a8)
            \\  --gpu-memory-utilization <f>      Fraction of GPU VRAM for auto-sizing (default: 0.90)
            \\  --ram-budget-mb <n>               Host RAM offload MiB (Inkling2/Qwen4; required >0 with --spill-dir for KV disk spill, default: 0)
            \\  --kv-resident <tokens>            Qwen4 QSA VRAM KV ring tokens/layer (0=off, host-authoritative streaming when >0)
            \\  --kv-host-tokens <tokens>         Qwen4 QSA host pinned KV mirror token capacity (0=auto, default: 0)
            \\  --spill-dir <dir>                 Disk spill directory (Inkling2/Qwen4; unsupported on lfm3_omni)
            \\  --speculator <auto|mtp|dflash2|dspark|none>
            \\                                    Speculative decoding mode (default: auto)
            \\  --mtp-model <dir|file>            Override/companion MTP weights (safetensors file or dir)
            \\  --dflash2-model <dir|file>        Companion DFlash2 draft model (safetensors file or dir)
            \\  --profile <off|step|phase|full>   Opt-in eBPF/AQL profiler + /debug/profile (default: off)
        ++ "\n" ++ AUTOTUNE_HELP_LINES ++
            \\  -h, --help                        Show this help message
            \\
        , .{}),
        .pack => try out.print(
            \\Usage: hix2 pack <model-dir> [out.hix2pack] [options]
            \\
            \\Arguments:
            \\  <model-dir>                       HuggingFace safetensors directory to repack
            \\  [out.hix2pack]                    Output path (default: <model-dir>/model.hix2pack)
            \\
            \\Options:
            \\  --prune-safetensors               Delete *.safetensors after verified pack
            \\  -h, --help                        Show this help message
            \\
        , .{}),
        .@"test" => try out.print(
            \\Usage: hix2 test <suite...> [options]
            \\
            \\Suites (pass one or more):
            \\  smoke | layer0 | decode | contract | prefill | concurrency | spec | vision
            \\  loader | hf [<org/repo>] | server | graphs | p2p | tp | ebpf | vpage
            \\  kv-offload | moe-offload | hi2v5 | real-inkling2 | real-qwen4
            \\  qwen4 | qwen4-e2e | qwen4-vision | qwen4-megakernel | qwen4-tp | lfm3 | vektor1
            \\
            \\Test Options (plus hardware/model flags from 'serve'):
            \\  --iters <n>                       Iterations for microbenchmarks (default: 200)
            \\  --ref <path>                      Reference tensor/binary path
            \\  --prefill-len <n>                 Prefill test length (default: 16384)
            \\  --prefill-chunk <32..2048>        Prefill chunk size
            \\  --golden-dir <dir>                Golden dir (lfm3; qwen4-vision requires --model <local-hf-checkpoint-dir> with config.json)
            \\  --vision-golden-dir <dir>         LFM3 vision golden directory
            \\  --video-golden-dir <dir>          LFM3 video golden directory
            \\  --audio-golden-dir <dir>          LFM3 audio golden directory
            \\  --speech-golden-dir <dir>         LFM3 speech golden directory
            \\  -h, --help                        Show this help message
            \\
        , .{}),
        .bench => try out.print(
            \\Usage: hix2 bench <suite...> [options]
            \\
            \\Suites (pass one or more):
            \\  attn | decode-l3 | sched | 16k1k | lfm3 | qwen4-kernels
            \\
            \\Bench Options (plus hardware/model flags from 'serve'):
            \\  --iters <n>                       Timed iterations (default: 200)
            \\  --prefill-len <n>                 Context / prefill length (default: 16384)
            \\  --profile                         Print per-op decode breakdown (bench lfm3)
            \\  -h, --help                        Show this help message
            \\
        , .{}),
        .quality => try out.print(
            \\Usage: hix2 quality --base <base.hix2pack> --quant <quant.hix2pack> --tokenizer <tokenizer.json> --text <corpus.txt> --gpus <N> [options]
            \\
            \\Required:
            \\  --base <base.hix2pack>            Baseline/base LFM3 .hix2pack
            \\  --quant <quant.hix2pack>          Quantized LFM3 .hix2pack to compare
            \\  --tokenizer <tokenizer.json>      HuggingFace tokenizer.json path
            \\  --text <corpus.txt>               UTF-8 evaluation corpus path
            \\  --gpus <N>                        GPU index to run on (single GPU)
            \\
            \\Options:
            \\  --max-tokens <n>                  Truncate encoded corpus to at most n tokens (n >= 2)
            \\  --target-bpw <2.75|3.0>           Gate profile bitrate (default: 3.0)
            \\  --activation <a16|a8>             Activation precision profile; a8 sets HIX2_A8_SIM=1 (default: a16)
            \\  --gate-tier <production|near>     Gate strictness tier (default: production)
            \\  --bootstrap <n>                   Deterministic 64-token block bootstrap samples for 95% CIs (default: 1000)
            \\  --min-tokens <n>                  Minimum scored corpus tokens required before scoring (default: 50000)
            \\  --out <report.json>               Write JSON quality report to path
            \\  --hsaco-dir <dir>                 Override .hsaco directory (env: HIX2_HSACO_DIR)
            \\  --arch <gfx...>                   Restrict runtime GPU arch selection
            \\  --backend <kfd|hip|cpu>           HAL backend (default: kfd)
            \\  --cpu-isa <auto|scalar|avx2|avx512> CPU SIMD ISA (default: auto)
            \\  --cpu-threads <n>                 CPU worker threads, 0=auto (default: 0)
            \\  -h, --help                        Show this help message
            \\
            \\Gate profiles (ppl_ratio / mean_kl / top1_agree):
            \\  3.0 a16  production 1.06/0.08/0.90 | near 1.03/0.03/0.94
            \\  2.75 a16 production 1.10/0.12/0.85 | near 1.06/0.06/0.90
            \\  3.0 a8   production 1.08/0.10/0.88 | near 1.05/0.05/0.92
            \\  2.75 a8  production 1.15/0.18/0.80 | near 1.10/0.10/0.86
            \\
        , .{}),
    }
}

pub fn resolveGpuList(c: *CliConfig, allocator: std.mem.Allocator, out: anytype) ![]u32 {
    var gpu_list = std.ArrayList(u32).empty;
    errdefer gpu_list.deinit(allocator);
    if (c.gpus_csv) |csv| {
        var it_g = std.mem.splitScalar(u8, csv, ',');
        while (it_g.next()) |tok| {
            const trimmed = std.mem.trim(u8, tok, " \t");
            if (trimmed.len == 0) continue;
            const idx = std.fmt.parseInt(u32, trimmed, 10) catch {
                try out.print("Error: invalid GPU index '{s}' in --gpus '{s}'\n", .{ trimmed, csv });
                return error.InvalidArgs;
            };
            try gpu_list.append(allocator, idx);
        }
        if (gpu_list.items.len == 0 or gpu_list.items.len > 8) {
            try out.print("Error: --gpus must specify 1..8 GPU indices (got '{s}')\n", .{csv});
            return error.InvalidArgs;
        }
        c.tp_world = @intCast(gpu_list.items.len);
        c.gpu_idx = gpu_list.items[0];
    } else {
        if (c.run_test_qwen4_tp or c.run_test_tp or c.run_test_p2p) {
            try out.print("Error: multi-GPU suites (tp, p2p, qwen4-tp) require explicit --gpus <id,id,...> (or HIX2_GPUS)\n", .{});
            return error.InvalidArgs;
        }
        try gpu_list.append(allocator, 0);
        c.tp_world = 1;
        c.gpu_idx = 0;
    }
    return gpu_list.toOwnedSlice(allocator);
}

test "applyArgs parses subcommands, positional args, and rejects removed flags" {
    var discard_buf: [512]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    // Empty invocation -> top-level help
    {
        var c = CliConfig{};
        const argv = [_][]const u8{};
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.help, c.command);
        try std.testing.expect(c.show_help);
    }

    // serve with positional model + minimal flags
    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "serve",             "BlivionIaG/Qwen3.8",
            "--gpus",            "4,5",
            "--host",            "127.0.0.1",
            "--port",            "9000",
            "--kv-cache",        "auto",
            "--ram-budget-mb",   "4096",
            "--kv-resident",     "16384",
            "--kv-host-tokens",  "1048576",
            "--spill-dir",       "/tmp/hix2-spill",
            "--max-active-seqs", "16",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.serve, c.command);
        try std.testing.expectEqualStrings("BlivionIaG/Qwen3.8", c.model_spec.?);
        try std.testing.expectEqualStrings("4,5", c.gpus_csv.?);
        try std.testing.expectEqualStrings("127.0.0.1", c.serve_host);
        try std.testing.expectEqual(@as(u16, 9000), c.serve_port);
        try std.testing.expect(c.kv_cache_mode_opt == null);
        try std.testing.expectEqual(@as(usize, 4096), c.ram_budget_mb);
        try std.testing.expectEqual(@as(u32, 16384), c.kv_resident_tokens);
        try std.testing.expectEqual(@as(usize, 1048576), c.kv_host_tokens);
        try std.testing.expectEqualStrings("/tmp/hix2-spill", c.spill_dir.?);
        try std.testing.expectEqual(@as(usize, 16), c.max_active_seqs);
        try std.testing.expect(c.shouldResolveModel());
    }

    // pack <dir> [out]
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "pack", "/weights/dir", "/tmp/out.hix2pack", "--prune-safetensors" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.pack, c.command);
        try std.testing.expectEqualStrings("/weights/dir", c.pack_model_dir.?);
        try std.testing.expectEqualStrings("/tmp/out.hix2pack", c.pack_out_path.?);
        try std.testing.expect(c.prune_safetensors);
    }

    // test multiple suites + hf positional repo
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "smoke", "vektor1", "lfm3", "--backend", "cpu", "--cpu-isa", "avx2", "--cpu-threads", "4" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.@"test", c.command);
        try std.testing.expect(c.run_smoke);
        try std.testing.expect(c.run_test_vektor1);
        try std.testing.expect(c.run_test_lfm3);
        try std.testing.expectEqual(hal.BackendKind.cpu, c.backend_kind);
        try std.testing.expectEqual(@as(usize, 4), c.cpu_threads);
    }

    // test hf <org/repo>
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "hf", "org/repo", "--offline" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expect(c.run_test_hf);
        try std.testing.expectEqualStrings("org/repo", c.test_hf_repo.?);
        try std.testing.expect(c.offline_mode);
        try std.testing.expect(!c.hasGpuAction());
    }

    // test qwen4-vision keeps model_spec without resolving/packing
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "qwen4-vision", "--golden-dir", "/tmp/g", "--model", "/tmp/m" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expect(c.run_test_qwen4_vision);
        try std.testing.expectEqualStrings("/tmp/g", c.golden_dir.?);
        try std.testing.expectEqualStrings("/tmp/m", c.model_spec.?);
        try std.testing.expect(!c.shouldResolveModel());
    }

    // bench lfm3 --profile
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "bench", "lfm3", "--model", "/tmp/lfm3.hix2pack", "--profile", "--iters", "10" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.bench, c.command);
        try std.testing.expect(c.run_bench_lfm3);
        try std.testing.expect(c.bench_profile);
        try std.testing.expectEqual(@as(u32, 10), c.iters);
        try std.testing.expect(c.shouldResolveModel());
    }

    // bench qwen4-kernels --gpus 0,1,2,3 --iters 30
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "bench", "qwen4-kernels", "--gpus", "0,1,2,3", "--iters", "30" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.bench, c.command);
        try std.testing.expect(c.run_bench_qwen4_kernels);
        try std.testing.expect(c.hasAnyBenchSuite());
        try std.testing.expect(c.hasGpuAction());
        try std.testing.expectEqualStrings("0,1,2,3", c.gpus_csv.?);
        try std.testing.expectEqual(@as(u32, 30), c.iters);
        try std.testing.expect(!c.shouldResolveModel());
    }

    // Reject removed internal flags on serve
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "--megakernel", "off" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
    // Reject test-only flags on serve
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "--iters", "5" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "applyEnv reads only minimal HIX2_* and HF_HUB_OFFLINE, and resolveGpuList infers tp" {
    var env_map = std.StringHashMap([]const u8).init(std.testing.allocator);
    defer env_map.deinit();
    try env_map.put("HIX2_MODEL", "/models/m.hix2pack");
    try env_map.put("HIX2_HOST", "127.0.0.1");
    try env_map.put("HIX2_PORT", "8123");
    try env_map.put("HIX2_GPUS", "4, 6");
    try env_map.put("HIX2_HSACO_DIR", "/custom/hsaco");
    try env_map.put("HF_HUB_OFFLINE", "1");
    // Removed env vars must have zero effect
    try env_map.put("HIX2_TP", "4");
    try env_map.put("HIX2_MAX_ACTIVE_SEQS", "64");

    var c = CliConfig{};
    try applyEnv(&c, env_map);
    try std.testing.expectEqualStrings("/models/m.hix2pack", c.model_spec.?);
    try std.testing.expectEqualStrings("127.0.0.1", c.serve_host);
    try std.testing.expectEqual(@as(u16, 8123), c.serve_port);
    try std.testing.expectEqualStrings("/custom/hsaco", c.hsaco_dir_opt.?);
    try std.testing.expect(c.offline_mode);
    try std.testing.expectEqual(continuous_batch.DEFAULT_MAX_ACTIVE_SEQS, c.max_active_seqs);

    var discard_buf: [256]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);
    const gpus = try resolveGpuList(&c, std.testing.allocator, &dw);
    defer std.testing.allocator.free(gpus);
    try std.testing.expectEqualSlices(u32, &.{ 4, 6 }, gpus);
    try std.testing.expectEqual(@as(u32, 2), c.tp_world);
    try std.testing.expectEqual(@as(u32, 4), c.gpu_idx);
}

test "applyArgs review hardening: nan utilization, missing operand, HIX2_MODEL override, explicit TP gpus" {
    var discard_buf: [512]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    // Reject non-finite --gpu-memory-utilization
    for ([_][]const u8{ "nan", "NaN", "inf", "-inf" }) |bad_util| {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--gpu-memory-utilization", bad_util };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }

    // Reject missing operand before recognized option, while accepting --spill-dir=-dashdir
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--spill-dir", "--offline" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
    // Missing operand before --hf-token=hf_secret must not print secret in diagnostics
    {
        var err_buf: [256]u8 = undefined;
        var ew = std.Io.Writer.fixed(&err_buf);
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--spill-dir", "--hf-token=hf_secret" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &ew));
        const written = err_buf[0..ew.end];
        try std.testing.expect(std.mem.indexOf(u8, written, "--hf-token") != null);
        try std.testing.expect(std.mem.indexOf(u8, written, "hf_secret") == null);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--spill-dir=-dashdir", "--offline" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqualStrings("-dashdir", c.spill_dir.?);
        try std.testing.expect(c.offline_mode);
    }
    // test/bench support --opt=val and dash-prefixed =val, and reject --profile=1
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "prefill", "--iters=7", "--golden-dir=-fixtures" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(@as(u32, 7), c.iters);
        try std.testing.expectEqualStrings("-fixtures", c.golden_dir.?);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "bench", "attn", "--prefill-len=2048", "--iters=4" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(@as(usize, 2048), c.prefill_len);
        try std.testing.expectEqual(@as(u32, 4), c.iters);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "bench", "lfm3", "--model", "/tmp/lfm3.hix2pack", "--profile=1" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }

    // Positional model overrides HIX2_MODEL, while a second positional model is still rejected
    {
        var env_map = std.StringHashMap([]const u8).init(std.testing.allocator);
        defer env_map.deinit();
        try env_map.put("HIX2_MODEL", "/models/a");
        var c = CliConfig{};
        try applyEnv(&c, env_map);
        const argv = [_][]const u8{ "serve", "/models/b" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqualStrings("/models/b", c.model_spec.?);
    }
    {
        var env_map = std.StringHashMap([]const u8).init(std.testing.allocator);
        defer env_map.deinit();
        try env_map.put("HIX2_MODEL", "/models/a");
        var c = CliConfig{};
        try applyEnv(&c, env_map);
        const argv = [_][]const u8{ "serve", "/models/b", "/models/c" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }

    // Multi-GPU suites require explicit --gpus
    for ([_][]const u8{ "tp", "p2p", "qwen4-tp" }) |suite| {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", suite };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectError(error.InvalidArgs, resolveGpuList(&c, std.testing.allocator, &dw));

        const argv_ok = [_][]const u8{ "test", suite, "--gpus", "2,3" };
        var it_ok = SliceArgIter{ .items = &argv_ok };
        var c_ok = CliConfig{};
        try applyArgs(&c_ok, &it_ok, &dw);
        const gpus = try resolveGpuList(&c_ok, std.testing.allocator, &dw);
        defer std.testing.allocator.free(gpus);
        try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, gpus);
    }

    // --moe-act accepts a8/a16 and rejects unknown values
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--moe-act", "a16" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(continuous_batch.MoePrefillAct.fp16, c.moe_prefill_act.?);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--moe-act=a8" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(continuous_batch.MoePrefillAct.int8, c.moe_prefill_act.?);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--moe-act", "fp8" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "applyArgs supports --profile <mode> on serve/test and rejects invalid values" {
    var discard_buf: [256]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--profile", "full" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(prof_mod.ProfMode.full, c.prof_mode);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "real-qwen4", "--profile=phase" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(prof_mod.ProfMode.phase, c.prof_mode);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--profile", "bogus" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "applyArgs parses quality subcommand and validates required flags" {
    var discard_buf: [512]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "quality",
            "--base",
            "/models/base.hix2pack",
            "--quant",
            "/models/quant.hix2pack",
            "--tokenizer",
            "/models/tokenizer.json",
            "--text",
            "/tmp/corpus.txt",
            "--gpus",
            "3",
            "--max-tokens",
            "128",
            "--out",
            "/tmp/report.json",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.quality, c.command);
        try std.testing.expectEqualStrings("/models/base.hix2pack", c.quality_base_path.?);
        try std.testing.expectEqualStrings("/models/quant.hix2pack", c.quality_quant_path.?);
        try std.testing.expectEqualStrings("/models/tokenizer.json", c.tokenizer_path.?);
        try std.testing.expectEqualStrings("/tmp/corpus.txt", c.quality_text_path.?);
        try std.testing.expectEqualStrings("3", c.gpus_csv.?);
        try std.testing.expectEqual(@as(usize, 128), c.quality_max_tokens_opt.?);
        try std.testing.expectEqualStrings("/tmp/report.json", c.quality_out_path.?);
        try std.testing.expect(c.hasGpuAction());
        try std.testing.expect(!c.shouldResolveModel());
    }

    // --help must short-circuit required-flag validation.
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "quality", "--help" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.quality, c.command);
        try std.testing.expect(c.show_help);
    }

    // Missing --base is reported by name.
    {
        var err_buf: [256]u8 = undefined;
        var ew = std.Io.Writer.fixed(&err_buf);
        var c = CliConfig{};
        const argv = [_][]const u8{
            "quality", "--quant", "/q", "--tokenizer", "/t", "--text", "/c", "--gpus", "0",
        };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &ew));
        try std.testing.expect(std.mem.indexOf(u8, err_buf[0..ew.end], "--base") != null);
    }

    // Missing --gpus is reported by name.
    {
        var err_buf: [256]u8 = undefined;
        var ew = std.Io.Writer.fixed(&err_buf);
        var c = CliConfig{};
        const argv = [_][]const u8{
            "quality", "--base", "/b", "--quant", "/q", "--tokenizer", "/t", "--text", "/c",
        };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &ew));
        try std.testing.expect(std.mem.indexOf(u8, err_buf[0..ew.end], "--gpus") != null);
    }

    // --max-tokens rejects values below 2.
    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "quality", "--base", "/b", "--quant", "/q", "--tokenizer", "/t", "--text", "/c", "--gpus", "0", "--max-tokens", "1",
        };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "applyArgs parses quality gate profiles and validates flags" {
    var discard_buf: [8192]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);
    defer cli_quality.resetOptions();

    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "quality",
            "--base",
            "/b",
            "--quant",
            "/q",
            "--tokenizer",
            "/t",
            "--text",
            "/c",
            "--gpus",
            "0",
            "--target-bpw",
            "2.75",
            "--activation",
            "a8",
            "--gate-tier",
            "near",
            "--bootstrap",
            "128",
            "--min-tokens",
            "4096",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.quality, c.command);
        try std.testing.expectEqual(ppl.TargetBpw.bpw_2_75, c.quality_target_bpw);
        try std.testing.expectEqual(ppl.Activation.a8, c.quality_activation);
        try std.testing.expectEqual(ppl.GateTier.near, c.quality_gate_tier);
        try std.testing.expectEqual(@as(usize, 128), c.quality_bootstrap);
        try std.testing.expectEqual(@as(usize, 4096), c.quality_min_tokens);
        const opts = cli_quality.getOptions();
        try std.testing.expectEqual(ppl.TargetBpw.bpw_2_75, opts.target_bpw);
        try std.testing.expectEqual(ppl.Activation.a8, opts.activation);
        try std.testing.expectEqual(ppl.GateTier.near, opts.gate_tier);
        try std.testing.expectEqual(@as(usize, 128), opts.bootstrap_samples);
        try std.testing.expectEqual(@as(usize, 4096), opts.min_tokens);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "quality", "--base", "/b", "--quant", "/q", "--tokenizer", "/t", "--text", "/c", "--gpus=0",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(ppl.TargetBpw.bpw_3_0, c.quality_target_bpw);
        try std.testing.expectEqual(ppl.Activation.a16, c.quality_activation);
        try std.testing.expectEqual(ppl.GateTier.production, c.quality_gate_tier);
        try std.testing.expectEqual(@as(usize, 1000), c.quality_bootstrap);
        try std.testing.expectEqual(@as(usize, 50000), c.quality_min_tokens);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "quality", "--base=/b", "--quant=/q", "--tokenizer=/t", "--text=/c", "--gpus=0",
            "--target-bpw=3.0", "--activation=a16", "--gate-tier=production", "--bootstrap=7", "--min-tokens=2",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(ppl.TargetBpw.bpw_3_0, c.quality_target_bpw);
        try std.testing.expectEqual(@as(usize, 7), c.quality_bootstrap);
        try std.testing.expectEqual(@as(usize, 2), c.quality_min_tokens);
    }

    const base_argv = [_][]const u8{ "quality", "--base", "/b", "--quant", "/q", "--tokenizer", "/t", "--text", "/c", "--gpus", "0" };
    const bad = [_]struct { flag: []const u8, val: []const u8 }{
        .{ .flag = "--target-bpw", .val = "2.5" },
        .{ .flag = "--activation", .val = "a4" },
        .{ .flag = "--gate-tier", .val = "strict" },
        .{ .flag = "--bootstrap", .val = "0" },
        .{ .flag = "--bootstrap", .val = "1000001" },
        .{ .flag = "--min-tokens", .val = "0" },
        .{ .flag = "--bootstrap", .val = "abc" },
        .{ .flag = "--min-tokens", .val = "abc" },
    };
    for (bad) |b| {
        var c = CliConfig{};
        var argv_buf: [24][]const u8 = undefined;
        var len: usize = 0;
        for (base_argv) |a| {
            argv_buf[len] = a;
            len += 1;
        }
        argv_buf[len] = b.flag;
        len += 1;
        argv_buf[len] = b.val;
        len += 1;
        var it = SliceArgIter{ .items = argv_buf[0..len] };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "quality", "--base", "/b", "--quant", "/q", "--tokenizer", "/t", "--text", "/c", "--gpus", "0", "--activation", "--min-tokens", "10" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "quality help lists gate profile flags" {
    var buf: [8192]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try printUsage(.quality, &w);
    const text = buf[0..w.end];
    for ([_][]const u8{ "--target-bpw", "--activation", "--gate-tier", "--bootstrap", "--min-tokens" }) |flag| {
        try std.testing.expect(std.mem.indexOf(u8, text, flag) != null);
    }
}

test "applyArgs supports --speculator and --mtp-model and rejects invalid values" {
    var discard_buf: [256]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&discard_buf);

    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--speculator=mtp", "--mtp-model", "/tmp/mtp.safetensors" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(spec.SpeculatorMode.mtp, c.speculator_mode);
        try std.testing.expectEqualStrings("/tmp/mtp.safetensors", c.mtp_model_spec.?);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--speculator", "bogus" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
}

test "applyArgs shares autotune flag parser with serve and preserves .off default" {
    var discard_buf: [256]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&discard_buf);

    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(live_autotune.AutotuneMode.off, c.autotune_mode);
        try std.testing.expectEqual(@as(?[]const u8, null), c.tune_cache_dir);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--autotune=bandit", "--tune-cache-dir", "/tmp/hix2_tune" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(live_autotune.AutotuneMode.bandit, c.autotune_mode);
        try std.testing.expectEqualStrings("/tmp/hix2_tune", c.tune_cache_dir.?);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--autotune", "bogus" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
}

pub const SliceArgIter = struct {
    items: []const []const u8,
    idx: usize = 0,

    pub fn next(self: *SliceArgIter) ?[]const u8 {
        if (self.idx >= self.items.len) return null;
        const v = self.items[self.idx];
        self.idx += 1;
        return v;
    }
};
