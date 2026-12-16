//! Centralized registry, documentation, and typed accessors for all `HIX2_*`
//! runtime environment variables across CLI, server, scheduler, loader, GPU,
//! and model subsystems.
//!
//! Precedence rule: explicit CLI flags always override environment variables,
//! which in turn override built-in defaults. All parsers preserve 100% backward
//! compatibility with existing variable names and fallback semantics.
const std = @import("std");

pub const Subsystem = enum {
    cli,
    gpu,
    sched,
    loader,
    model_qwen4,
    speculator,
    external_hf,
};

pub const EnvVarDoc = struct {
    name: [:0]const u8,
    subsystem: Subsystem,
    values: []const u8,
    default_value: []const u8,
    description: []const u8,
};

pub const Names = struct {
    // CLI & server startup (`src/cli/args.zig`)
    pub const model: [:0]const u8 = "HIX2_MODEL";
    pub const host: [:0]const u8 = "HIX2_HOST";
    pub const port: [:0]const u8 = "HIX2_PORT";
    pub const gpus: [:0]const u8 = "HIX2_GPUS";
    pub const hsaco_dir: [:0]const u8 = "HIX2_HSACO_DIR";

    // Live autotuner & cache (`src/cli/serve.zig`, `src/gpu/live_autotune.zig`)
    pub const autotune: [:0]const u8 = "HIX2_AUTOTUNE";
    pub const tune_cache_dir: [:0]const u8 = "HIX2_TUNE_CACHE_DIR";

    // Zero-ROCm profiler & P2P collective (`src/sched/prof.zig`, `src/sched/p2p_tp.zig`, `src/server/io_uring_http.zig`)
    pub const prof: [:0]const u8 = "HIX2_PROF";
    pub const p2p_no_ti8: [:0]const u8 = "HIX2_P2P_NO_TI8";

    // Checkpoint & speculative weight loaders (`src/loader/hix2pack.zig`, `src/loader/dflash2_weights.zig`)
    pub const drop_page_cache: [:0]const u8 = "HIX2_DROP_PAGE_CACHE";
    pub const dflash2_fp16: [:0]const u8 = "HIX2_DFLASH2_FP16";

    // Qwen4 weight loading, sharding, megakernel & E2E test (`src/model/qwen4/*.zig`)
    pub const pack_mmap: [:0]const u8 = "HIX2_PACK_MMAP";
    pub const ple_prefault: [:0]const u8 = "HIX2_PLE_PREFAULT";
    pub const load_prof: [:0]const u8 = "HIX2_LOAD_PROF";
    pub const qwen4_hc_shard: [:0]const u8 = "HIX2_QWEN4_HC_SHARD";
    pub const qwen4_moe_ep: [:0]const u8 = "HIX2_QWEN4_MOE_EP";
    pub const qwen4_no_mega: [:0]const u8 = "HIX2_QWEN4_NO_MEGA";
    pub const qwen4_no_graphs: [:0]const u8 = "HIX2_QWEN4_NO_GRAPHS";
    pub const qwen4_mixed_prefill_chunk: [:0]const u8 = "HIX2_QWEN4_MIXED_PREFILL_CHUNK";
    pub const qwen4_hc_hybrid: [:0]const u8 = "HIX2_QWEN4_HC_HYBRID";
    pub const qwen4_hc_up_shard: [:0]const u8 = "HIX2_QWEN4_HC_UP_SHARD";
    pub const qwen4_mega_profile: [:0]const u8 = "HIX2_QWEN4_MEGA_PROFILE";
    pub const qwen4_mega_ctas: [:0]const u8 = "HIX2_QWEN4_MEGA_CTAS";
    pub const qwen4_gen_tokens: [:0]const u8 = "HIX2_QWEN4_GEN_TOKENS";

    // Speculative decoding (`src/model/qwen4/mtp.zig`, `src/model/qwen4/dflash2.zig`, `src/model/qwen4/megakernel.zig`)
    pub const mtp_prof: [:0]const u8 = "HIX2_MTP_PROF";
    pub const mtp_no_mega: [:0]const u8 = "HIX2_MTP_NO_MEGA";
    pub const mtp_max_draft: [:0]const u8 = "HIX2_MTP_MAX_DRAFT";
    pub const mtp_batch_spec: [:0]const u8 = "HIX2_MTP_BATCH_SPEC";
    pub const dflash2_prof: [:0]const u8 = "HIX2_DFLASH2_PROF";

    // Standard HuggingFace & POSIX vars read alongside HIX2_*
    pub const hf_hub_offline: [:0]const u8 = "HF_HUB_OFFLINE";
    pub const hf_home: [:0]const u8 = "HF_HOME";
    pub const hf_token: [:0]const u8 = "HF_TOKEN";
    pub const hugging_face_hub_token: [:0]const u8 = "HUGGING_FACE_HUB_TOKEN";
    pub const hf_endpoint: [:0]const u8 = "HF_ENDPOINT";
    pub const home: [:0]const u8 = "HOME";
};

/// Complete catalog of all `HIX2_*` environment variables (plus `HF_HUB_OFFLINE`).
pub const HIX2_ENV_DOCS = [_]EnvVarDoc{
    .{ .name = Names.model, .subsystem = .cli, .values = "<org/repo|dir|pack>", .default_value = "null", .description = "Model source (overridden by --model or positional arg)" },
    .{ .name = Names.host, .subsystem = .cli, .values = "<ipv4>", .default_value = "0.0.0.0", .description = "HTTP server bind IPv4 address (overridden by --host)" },
    .{ .name = Names.port, .subsystem = .cli, .values = "<0..65535>", .default_value = "8000", .description = "HTTP server listen port (overridden by --port)" },
    .{ .name = Names.gpus, .subsystem = .cli, .values = "<id|id,id,...>", .default_value = "0", .description = "GPU index or comma-separated TP GPU list (overridden by --gpus)" },
    .{ .name = Names.hsaco_dir, .subsystem = .cli, .values = "<dir>", .default_value = "auto", .description = "Override .hsaco kernel directory (overridden by --hsaco-dir)" },
    .{ .name = Names.autotune, .subsystem = .gpu, .values = "off|calibrate|bandit", .default_value = "off", .description = "Opt-in SKU kernel autotuner mode (overridden by --autotune)" },
    .{ .name = Names.tune_cache_dir, .subsystem = .gpu, .values = "<dir>", .default_value = "~/.cache/hix2", .description = "Autotune SKU JSON cache directory (overridden by --tune-cache-dir)" },
    .{ .name = Names.prof, .subsystem = .sched, .values = "off|0|false|step|1|true|phase|2|full|3", .default_value = "off", .description = "Opt-in zero-ROCm AQL/KFD/USDT profiler (overridden by --profile)" },
    .{ .name = Names.p2p_no_ti8, .subsystem = .sched, .values = "0|1", .default_value = "0 (ti8 enabled)", .description = "Set to 1 to disable quantized ti8 P2P all-reduce" },
    .{ .name = Names.drop_page_cache, .subsystem = .loader, .values = "0|1", .default_value = "auto", .description = "Override .hix2pack POSIX_FADV_DONTNEED page-cache eviction" },
    .{ .name = Names.dflash2_fp16, .subsystem = .loader, .values = "1|true|0|false", .default_value = "0 (w8a16)", .description = "Load DFlash2 drafter weights in FP16 instead of W8A16" },
    .{ .name = Names.pack_mmap, .subsystem = .model_qwen4, .values = "0|1", .default_value = "auto (!drop_page_cache)", .description = "Force enable (1) or disable (0) zero-copy mmap for Qwen4 pack" },
    .{ .name = Names.ple_prefault, .subsystem = .model_qwen4, .values = "0|1", .default_value = "1", .description = "Set to 0 to disable parallel PLE N-gram shard prefaulting" },
    .{ .name = Names.load_prof, .subsystem = .model_qwen4, .values = "<any>", .default_value = "unset", .description = "Log detailed Qwen4 weight-load timing breakdown when set" },
    .{ .name = Names.qwen4_hc_shard, .subsystem = .model_qwen4, .values = "0|1", .default_value = "0", .description = "Set to 1 to force HyperConnection sharding across TP ranks" },
    .{ .name = Names.qwen4_moe_ep, .subsystem = .model_qwen4, .values = "0|1", .default_value = "1 (auto)", .description = "Set to 0 to disable HI2 v6 MoE expert parallelism on TP>1" },
    .{ .name = Names.qwen4_no_mega, .subsystem = .model_qwen4, .values = "0|1", .default_value = "0", .description = "Set to 1 to disable Qwen4 persistent decode megakernel" },
    .{ .name = Names.qwen4_no_graphs, .subsystem = .model_qwen4, .values = "0|1", .default_value = "0", .description = "Set to 1 to disable Qwen4 AQL graph capture/replay" },
    .{ .name = Names.qwen4_mixed_prefill_chunk, .subsystem = .model_qwen4, .values = "<u32 > 0>", .default_value = "auto", .description = "Override Qwen4 mixed-batch prefill chunk size (clamped to max_chunk)" },
    .{ .name = Names.qwen4_hc_hybrid, .subsystem = .model_qwen4, .values = "0|1", .default_value = "1", .description = "Set to 0 to disable Qwen4 HC hybrid prefill path" },
    .{ .name = Names.qwen4_hc_up_shard, .subsystem = .model_qwen4, .values = "0|1", .default_value = "0", .description = "Set to 1 to enable Qwen4 HC up-projection TP sharding" },
    .{ .name = Names.qwen4_mega_profile, .subsystem = .model_qwen4, .values = "0|1", .default_value = "0", .description = "Set to 1 to select profiled Qwen4 megakernel variant" },
    .{ .name = Names.qwen4_mega_ctas, .subsystem = .model_qwen4, .values = "<u32 >= 1>", .default_value = "auto", .description = "Override Qwen4 megakernel persistent CTA count (clamped to HW cap)" },
    .{ .name = Names.qwen4_gen_tokens, .subsystem = .model_qwen4, .values = "<4..1024>", .default_value = "16", .description = "Override token count generated by test real-qwen4" },
    .{ .name = Names.mtp_prof, .subsystem = .speculator, .values = "<any>", .default_value = "unset", .description = "Enable Qwen4 MTP & verify-megakernel profiling when set" },
    .{ .name = Names.mtp_no_mega, .subsystem = .speculator, .values = "0|1", .default_value = "0", .description = "Set to 1 to disable Qwen4 MTP draft persistent monokernel" },
    .{ .name = Names.mtp_max_draft, .subsystem = .speculator, .values = "<1..MAX_MTP_DRAFT>", .default_value = "MAX_MTP_DRAFT", .description = "Cap Qwen4 MTP speculative draft length" },
    .{ .name = Names.mtp_batch_spec, .subsystem = .speculator, .values = "0|false|1|true", .default_value = "1", .description = "Set to 0 or false to disable batched MTP speculation" },
    .{ .name = Names.dflash2_prof, .subsystem = .speculator, .values = "<any>", .default_value = "unset", .description = "Enable DFlash2 speculative drafting profiler when set" },
};

// ---------------------------------------------------------------------------
// Generic map & process-environment accessors
// ---------------------------------------------------------------------------

pub fn getNonEmptyFromMap(em: anytype, key: []const u8) ?[]const u8 {
    const v = em.get(key) orelse return null;
    return if (v.len > 0) v else null;
}

pub fn getSlice(key: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(key) orelse return null;
    const s = std.mem.sliceTo(raw, 0);
    return if (s.len > 0) s else null;
}

pub fn getRawSlice(key: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(key) orelse return null;
    return std.mem.sliceTo(raw, 0);
}

pub fn isPresent(key: [*:0]const u8) bool {
    return std.c.getenv(key) != null;
}

pub fn parseBoolTrue(s: []const u8) bool {
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
}

pub fn parseBoolZeroFalse(s: []const u8) bool {
    return !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false"));
}

pub fn parseOptionalOneZero(s: []const u8) ?bool {
    if (std.mem.eql(u8, s, "1")) return true;
    if (std.mem.eql(u8, s, "0")) return false;
    return null;
}

pub fn parseIntInRange(comptime T: type, s: []const u8, min_val: T, max_val: T) ?T {
    const parsed = std.fmt.parseInt(T, s, 10) catch return null;
    if (parsed < min_val or parsed > max_val) return null;
    return parsed;
}

// ---------------------------------------------------------------------------
// CLI map-backed getters (`applyEnv`)
// ---------------------------------------------------------------------------

pub fn getModel(em: anytype) ?[]const u8 {
    return getNonEmptyFromMap(em, Names.model);
}

pub fn getHost(em: anytype) ?[]const u8 {
    return getNonEmptyFromMap(em, Names.host);
}

pub fn getPort(em: anytype) !?u16 {
    const raw = getNonEmptyFromMap(em, Names.port) orelse return null;
    return std.fmt.parseInt(u16, raw, 10) catch return error.InvalidArgs;
}

pub fn getGpus(em: anytype) ?[]const u8 {
    return getNonEmptyFromMap(em, Names.gpus);
}

pub fn getHsacoDir(em: anytype) ?[]const u8 {
    return getNonEmptyFromMap(em, Names.hsaco_dir);
}

pub fn isHfHubOffline(em: anytype) bool {
    const v = getNonEmptyFromMap(em, Names.hf_hub_offline) orelse return false;
    return parseBoolTrue(v);
}

// ---------------------------------------------------------------------------
// Process-wide typed getters (100% backward-compatible fallbacks)
// ---------------------------------------------------------------------------

pub fn getAutotuneRaw() ?[]const u8 {
    return getRawSlice(Names.autotune);
}

pub fn getTuneCacheDir() ?[]const u8 {
    return getSlice(Names.tune_cache_dir);
}

pub fn getHomeDir() ?[]const u8 {
    return getSlice(Names.home);
}

pub fn getProfRaw() ?[]const u8 {
    return getRawSlice(Names.prof);
}

pub fn getP2pUseTi8() bool {
    const s = getRawSlice(Names.p2p_no_ti8) orelse return true;
    return !std.mem.eql(u8, s, "1");
}

pub fn getDropPageCacheOverride() ?bool {
    const s = getRawSlice(Names.drop_page_cache) orelse return null;
    return parseOptionalOneZero(s);
}

pub fn getDFlash2Fp16() bool {
    const s = getRawSlice(Names.dflash2_fp16) orelse return false;
    return parseBoolTrue(s);
}

pub fn getPackMmapOverride() ?bool {
    const s = getRawSlice(Names.pack_mmap) orelse return null;
    return parseOptionalOneZero(s);
}

pub fn getPlePrefaultEnabled() bool {
    const s = getRawSlice(Names.ple_prefault) orelse return true;
    return !std.mem.eql(u8, s, "0");
}

pub fn isLoadProfEnabled() bool {
    return isPresent(Names.load_prof);
}

pub fn getQwen4HcShard() bool {
    const s = getRawSlice(Names.qwen4_hc_shard) orelse return false;
    return std.mem.eql(u8, s, "1");
}

pub fn getQwen4MoeEpEnabled() bool {
    const s = getRawSlice(Names.qwen4_moe_ep) orelse return true;
    return !std.mem.eql(u8, s, "0");
}

pub fn getQwen4NoMega() bool {
    const s = getRawSlice(Names.qwen4_no_mega) orelse return false;
    return std.mem.eql(u8, s, "1");
}

pub fn getQwen4NoGraphs() bool {
    const s = getRawSlice(Names.qwen4_no_graphs) orelse return false;
    return std.mem.eql(u8, s, "1");
}

pub fn getQwen4MixedPrefillChunk() ?u32 {
    const s = getRawSlice(Names.qwen4_mixed_prefill_chunk) orelse return null;
    return parseIntInRange(u32, s, 1, std.math.maxInt(u32));
}

pub fn getQwen4HcHybrid() bool {
    const s = getRawSlice(Names.qwen4_hc_hybrid) orelse return true;
    return !std.mem.eql(u8, s, "0");
}

pub fn getQwen4HcUpShard() bool {
    const s = getRawSlice(Names.qwen4_hc_up_shard) orelse return false;
    return std.mem.eql(u8, s, "1");
}

pub fn getQwen4MegaProfile() bool {
    const s = getRawSlice(Names.qwen4_mega_profile) orelse return false;
    return std.mem.eql(u8, s, "1");
}

pub fn getQwen4MegaCtas() ?u32 {
    const s = getRawSlice(Names.qwen4_mega_ctas) orelse return null;
    return parseIntInRange(u32, s, 1, std.math.maxInt(u32));
}

pub fn getQwen4GenTokens() ?usize {
    const s = getRawSlice(Names.qwen4_gen_tokens) orelse return null;
    return parseIntInRange(usize, s, 4, 1024);
}

pub fn isMtpProfEnabled() bool {
    return isPresent(Names.mtp_prof);
}

pub fn isMtpNoMega() bool {
    const s = getRawSlice(Names.mtp_no_mega) orelse return false;
    return parseBoolTrue(s);
}

pub fn getMtpMaxDraft(default_max: u32) u32 {
    const s = getRawSlice(Names.mtp_max_draft) orelse return default_max;
    const parsed = std.fmt.parseInt(u32, s, 10) catch return default_max;
    return @min(default_max, @max(@as(u32, 1), parsed));
}

pub fn isMtpBatchSpecEnabled() bool {
    const s = getRawSlice(Names.mtp_batch_spec) orelse return true;
    return parseBoolZeroFalse(s);
}

pub fn isDFlash2ProfEnabled() bool {
    return isPresent(Names.dflash2_prof);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "HIX2_ENV_DOCS lists unique HIX2_* names and covers parsers cleanly" {
    for (HIX2_ENV_DOCS, 0..) |doc, i| {
        try std.testing.expect(std.mem.startsWith(u8, doc.name, "HIX2_"));
        try std.testing.expect(doc.values.len > 0);
        try std.testing.expect(doc.default_value.len > 0);
        try std.testing.expect(doc.description.len > 0);
        for (HIX2_ENV_DOCS[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, doc.name, other.name));
        }
    }

    try std.testing.expect(parseBoolTrue("1"));
    try std.testing.expect(parseBoolTrue("true"));
    try std.testing.expect(parseBoolTrue("TRUE"));
    try std.testing.expect(!parseBoolTrue("0"));
    try std.testing.expect(!parseBoolTrue("false"));

    try std.testing.expect(!parseBoolZeroFalse("0"));
    try std.testing.expect(!parseBoolZeroFalse("false"));
    try std.testing.expect(!parseBoolZeroFalse("FALSE"));
    try std.testing.expect(parseBoolZeroFalse("1"));
    try std.testing.expect(parseBoolZeroFalse("true"));

    try std.testing.expectEqual(@as(?bool, true), parseOptionalOneZero("1"));
    try std.testing.expectEqual(@as(?bool, false), parseOptionalOneZero("0"));
    try std.testing.expectEqual(@as(?bool, null), parseOptionalOneZero("auto"));

    try std.testing.expectEqual(@as(?u32, 64), parseIntInRange(u32, "64", 1, 1024));
    try std.testing.expectEqual(@as(?u32, null), parseIntInRange(u32, "0", 1, 1024));
    try std.testing.expectEqual(@as(?u32, null), parseIntInRange(u32, "2048", 1, 1024));
    try std.testing.expectEqual(@as(?u32, null), parseIntInRange(u32, "abc", 1, 1024));
}

test "map-backed CLI env accessors parse values and reject invalid port" {
    var env_map = std.StringHashMap([]const u8).init(std.testing.allocator);
    defer env_map.deinit();

    try env_map.put(Names.model, "/models/qwen4.hix2pack");
    try env_map.put(Names.host, "");
    try env_map.put(Names.port, "8088");
    try env_map.put(Names.gpus, "1,2");
    try env_map.put(Names.hsaco_dir, "/opt/hsaco");
    try env_map.put(Names.hf_hub_offline, "TRUE");

    try std.testing.expectEqualStrings("/models/qwen4.hix2pack", getModel(env_map).?);
    try std.testing.expectEqual(@as(?[]const u8, null), getHost(env_map));
    try std.testing.expectEqual(@as(?u16, 8088), try getPort(env_map));
    try std.testing.expectEqualStrings("1,2", getGpus(env_map).?);
    try std.testing.expectEqualStrings("/opt/hsaco", getHsacoDir(env_map).?);
    try std.testing.expect(isHfHubOffline(env_map));

    try env_map.put(Names.port, "70000");
    try std.testing.expectError(error.InvalidArgs, getPort(env_map));
}
