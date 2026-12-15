const std = @import("std");
const linux = std.os.linux;
const hf_hub = @import("../loader/hf_hub.zig");
const hix2pack = @import("../loader/hix2pack.zig");
const model_config = @import("../loader/model_config.zig");
const model_pack = @import("../model/pack.zig");

pub const ResolvedModel = struct {
    allocator: std.mem.Allocator,
    pack_path: []u8,
    tokenizer_path: ?[]u8 = null,
    served_model_name: []u8,
    config: model_config.ModelConfig = .{},
    eos_token_id: ?u32 = null,
    snapshot_dir: ?[]u8 = null,
    from_cache: bool = false,
    packed_now: bool = false,
    pruned_bytes: u64 = 0,
    pruned_files: usize = 0,

    pub fn deinit(self: *ResolvedModel) void {
        self.allocator.free(self.pack_path);
        if (self.tokenizer_path) |tp| self.allocator.free(tp);
        self.allocator.free(self.served_model_name);
        if (self.snapshot_dir) |sd| self.allocator.free(sd);
    }
};

pub const ResolveOptions = struct {
    model_spec: ?[]const u8 = null,
    pack_file_override: ?[]const u8 = null,
    model_dir_override: ?[]const u8 = null,
    tokenizer_override: ?[]const u8 = null,
    served_model_name_override: ?[]const u8 = null,
    revision: ?[]const u8 = null,
    cache_dir: ?[]const u8 = null,
    hf_token: ?[]const u8 = null,
    offline: bool = false,
    prune_safetensors: bool = false,
};

pub const PruneStats = struct {
    files_removed: usize = 0,
    bytes_freed: u64 = 0,
};

fn pathExists(io: std.Io, path: []const u8) bool {
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

fn canOpenPack(allocator: std.mem.Allocator, pack_path: []const u8) bool {
    var s = hix2pack.Hix2PackStream.open(allocator, pack_path, false, false) catch return false;
    s.deinit();
    return true;
}

fn loadConfigFromPackPath(allocator: std.mem.Allocator, pack_path: []const u8) ?model_config.ModelConfig {
    var s = hix2pack.Hix2PackStream.open(allocator, pack_path, false, false) catch return null;
    defer s.deinit();
    return (hix2pack.loadModelConfigFromPack(allocator, &s) catch null);
}

fn readConfigMetadataInDirOrPack(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8, pack_path: ?[]const u8) !model_config.ModelConfig {
    if (try model_config.loadFromDir(allocator, io, dir_path)) |mc| {
        try mc.validateKernelSupport();
        return mc;
    }
    if (pack_path) |pp| {
        if (loadConfigFromPackPath(allocator, pp)) |mc| {
            try mc.validateKernelSupport();
            return mc;
        }
    }
    return .{};
}

pub fn extractWeightMapFiles(allocator: std.mem.Allocator, index_json_bytes: []const u8) ![][]u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, index_json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidSafetensorsIndex;
    const wm = parsed.value.object.get("weight_map") orelse return error.InvalidSafetensorsIndex;
    if (wm != .object) return error.InvalidSafetensorsIndex;

    var seen = std.StringHashMap(void).init(allocator);
    defer seen.deinit();
    var files = std.ArrayList([]u8).empty;
    errdefer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }

    var it = wm.object.iterator();
    while (it.next()) |entry| {
        if (entry.value_ptr.* != .string) continue;
        const fname = entry.value_ptr.*.string;
        if (fname.len == 0 or seen.contains(fname)) continue;
        try seen.put(fname, {});
        try files.append(allocator, try allocator.dupe(u8, fname));
    }
    return try files.toOwnedSlice(allocator);
}

fn defaultServedNameForPath(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const trimmed = std.mem.trimEnd(u8, path, "/");
    const base = std.fs.path.basename(trimmed);
    if (std.mem.endsWith(u8, base, ".hix2pack")) {
        if (std.mem.eql(u8, base, "model.hix2pack")) {
            if (std.fs.path.dirname(trimmed)) |parent| {
                const pbase = std.fs.path.basename(parent);
                if (pbase.len > 0 and !std.mem.eql(u8, pbase, "tmp")) {
                    return try allocator.dupe(u8, pbase);
                }
            }
        }
        const stem = base[0 .. base.len - ".hix2pack".len];
        if (stem.len > 0) return try allocator.dupe(u8, stem);
    } else if (base.len > 0) {
        return try allocator.dupe(u8, base);
    }
    return try allocator.dupe(u8, "inkling-2-mini");
}

/// Safely deletes only top-level `*.safetensors` regular files in `dir_path`
/// after verifying `verify_pack_path` opens cleanly as a valid `.hix2pack`.
pub fn pruneSafetensorsInDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    verify_pack_path: []const u8,
) !PruneStats {
    if (!canOpenPack(allocator, verify_pack_path)) return error.CannotPruneWithoutValidPack;

    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);

    var to_delete = std.ArrayList([]u8).empty;
    defer {
        for (to_delete.items) |n| allocator.free(n);
        to_delete.deinit(allocator);
    }

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        try to_delete.append(allocator, try allocator.dupe(u8, entry.name));
    }

    var stats: PruneStats = .{};
    for (to_delete.items) |name| {
        var fsize: u64 = 0;
        if (dir.openFile(io, name, .{})) |f| {
            fsize = f.length(io) catch 0;
            f.close(io);
        } else |_| {}
        try dir.deleteFile(io, name);
        stats.files_removed += 1;
        stats.bytes_freed += fsize;
    }
    return stats;
}

fn prepareDirPack(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    opts: ResolveOptions,
    default_served_name: []const u8,
    out: anytype,
) !ResolvedModel {
    const pack_path = if (opts.pack_file_override) |pf|
        try allocator.dupe(u8, pf)
    else
        try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{dir_path});
    errdefer allocator.free(pack_path);

    var cfg_info = try readConfigMetadataInDirOrPack(allocator, io, dir_path, if (canOpenPack(allocator, pack_path)) pack_path else null);

    var from_cache = false;
    var packed_now = false;
    if (canOpenPack(allocator, pack_path)) {
        from_cache = true;
    } else {
        const idx_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{dir_path});
        defer allocator.free(idx_path);
        const mono_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{dir_path});
        defer allocator.free(mono_path);
        if (!pathExists(io, idx_path) and !pathExists(io, mono_path)) {
            return error.MissingModelWeights;
        }
        try out.print("[pack] packing HF checkpoint '{s}' -> '{s}' (embed DSpark 32K hot vocab)...\n", .{ dir_path, pack_path });
        try out.flush();
        _ = try model_pack.packCheckpointAtomic(allocator, dir_path, pack_path, out);
        packed_now = true;
        if (loadConfigFromPackPath(allocator, pack_path)) |mc_pack| cfg_info = mc_pack;
    }

    var pruned_bytes: u64 = 0;
    var pruned_files: usize = 0;
    if (opts.prune_safetensors) {
        const st = try pruneSafetensorsInDir(allocator, io, dir_path, pack_path);
        pruned_files = st.files_removed;
        pruned_bytes = st.bytes_freed;
        if (st.files_removed > 0) {
            try out.print("[prune] removed {d} safetensors file(s), freed {d} MiB\n", .{ st.files_removed, st.bytes_freed / (1024 * 1024) });
            try out.flush();
        }
    }

    var tok_path: ?[]u8 = null;
    if (opts.tokenizer_override) |to| {
        tok_path = try allocator.dupe(u8, to);
    } else {
        const cand = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{dir_path});
        if (pathExists(io, cand)) {
            tok_path = cand;
        } else {
            allocator.free(cand);
            const compat = try std.fmt.allocPrint(allocator, "{s}/tokenizer-compat/tokenizer.json", .{dir_path});
            if (pathExists(io, compat)) {
                tok_path = compat;
            } else {
                allocator.free(compat);
            }
        }
    }
    errdefer if (tok_path) |tp| allocator.free(tp);

    const served = try allocator.dupe(u8, opts.served_model_name_override orelse default_served_name);
    errdefer allocator.free(served);
    const snap_dup = try allocator.dupe(u8, dir_path);

    return .{
        .allocator = allocator,
        .pack_path = pack_path,
        .tokenizer_path = tok_path,
        .served_model_name = served,
        .config = cfg_info,
        .eos_token_id = cfg_info.eos_token_id,
        .snapshot_dir = snap_dup,
        .from_cache = from_cache,
        .packed_now = packed_now,
        .pruned_bytes = pruned_bytes,
        .pruned_files = pruned_files,
    };
}

fn ensureDownloadedRepoFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    meta: *const hf_hub.RepoMeta,
    snap_dir: []const u8,
    filename: []const u8,
    token: ?[]const u8,
    endpoint: []const u8,
    log_out: anytype,
) !bool {
    const info = meta.findFile(filename) orelse return false;
    const dst = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ snap_dir, filename });
    defer allocator.free(dst);
    try hf_hub.downloadRepoFile(allocator, io, meta.repo_id, meta.sha, info, dst, token, endpoint, log_out);
    return true;
}

/// Resolves `--model`, `--pack-file`, and/or `--model-dir` into a runnable `.hix2pack` + tokenizer + model name.
pub fn resolveAndPrepareModel(
    allocator: std.mem.Allocator,
    io: std.Io,
    environ: *const std.process.Environ.Map,
    opts: ResolveOptions,
    out: anytype,
) !ResolvedModel {
    if (opts.model_spec == null) {
        if (opts.pack_file_override) |pf| {
            const def_name = try defaultServedNameForPath(allocator, pf);
            defer allocator.free(def_name);
            var mc: model_config.ModelConfig = .{};
            if (opts.model_dir_override) |md| {
                mc = try readConfigMetadataInDirOrPack(allocator, io, md, pf);
            } else if (std.fs.path.dirname(pf)) |pdir| {
                mc = readConfigMetadataInDirOrPack(allocator, io, pdir, pf) catch .{};
            } else if (loadConfigFromPackPath(allocator, pf)) |pm| {
                mc = pm;
            }
            var tok_path: ?[]u8 = if (opts.tokenizer_override) |t| try allocator.dupe(u8, t) else null;
            if (tok_path == null) {
                if (opts.model_dir_override) |md| {
                    const c = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{md});
                    if (pathExists(io, c)) tok_path = c else allocator.free(c);
                } else if (std.fs.path.dirname(pf)) |pdir| {
                    const c = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{pdir});
                    if (pathExists(io, c)) tok_path = c else allocator.free(c);
                }
            }
            return .{
                .allocator = allocator,
                .pack_path = try allocator.dupe(u8, pf),
                .tokenizer_path = tok_path,
                .served_model_name = try allocator.dupe(u8, opts.served_model_name_override orelse def_name),
                .config = mc,
                .eos_token_id = mc.eos_token_id,
                .from_cache = true,
            };
        }
        if (opts.model_dir_override) |md| {
            const def_name = try defaultServedNameForPath(allocator, md);
            defer allocator.free(def_name);
            return try prepareDirPack(allocator, io, md, opts, def_name, out);
        }
        return error.NoModelSpecified;
    }

    const parsed = try hf_hub.parseModelSpec(io, opts.model_spec.?);
    switch (parsed.kind) {
        .local_pack => {
            const def_name = try defaultServedNameForPath(allocator, parsed.target);
            defer allocator.free(def_name);
            var mc: model_config.ModelConfig = .{};
            var tok_path: ?[]u8 = if (opts.tokenizer_override) |t| try allocator.dupe(u8, t) else null;
            if (std.fs.path.dirname(parsed.target)) |pdir| {
                mc = readConfigMetadataInDirOrPack(allocator, io, pdir, parsed.target) catch .{};
                if (tok_path == null) {
                    const c = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{pdir});
                    if (pathExists(io, c)) tok_path = c else allocator.free(c);
                }
            } else if (loadConfigFromPackPath(allocator, parsed.target)) |pm| {
                mc = pm;
            }
            return .{
                .allocator = allocator,
                .pack_path = try allocator.dupe(u8, parsed.target),
                .tokenizer_path = tok_path,
                .served_model_name = try allocator.dupe(u8, opts.served_model_name_override orelse def_name),
                .config = mc,
                .eos_token_id = mc.eos_token_id,
                .from_cache = true,
            };
        },
        .local_dir => {
            const def_name = try defaultServedNameForPath(allocator, parsed.target);
            defer allocator.free(def_name);
            return try prepareDirPack(allocator, io, parsed.target, opts, def_name, out);
        },
        .hf_repo => {
            const rev = parsed.inline_revision orelse opts.revision orelse hf_hub.DEFAULT_REVISION;
            const cache_dir = try hf_hub.resolveCacheDir(allocator, io, opts.cache_dir, environ);
            defer allocator.free(cache_dir);

            if (opts.offline) {
                const cached_sha = (try hf_hub.readCachedRevisionSha(allocator, io, cache_dir, parsed.target, rev)) orelse
                    return error.OfflineCacheMiss;
                defer allocator.free(cached_sha);
                const snap_dir = try hf_hub.snapshotDirPath(allocator, cache_dir, parsed.target, cached_sha);
                defer allocator.free(snap_dir);
                return try prepareDirPack(allocator, io, snap_dir, opts, parsed.target, out);
            }

            const endpoint = hf_hub.resolveHfEndpoint(environ);
            const token = try hf_hub.resolveHfToken(allocator, io, opts.hf_token, environ);
            defer if (token) |t| allocator.free(t);

            try out.print("[hf] resolving {s}@{s} from {s}...\n", .{ parsed.target, rev, endpoint });
            try out.flush();

            var meta = try hf_hub.fetchRepoMeta(allocator, io, parsed.target, rev, token, endpoint);
            defer meta.deinit();

            const snap_dir = try hf_hub.snapshotDirPath(allocator, cache_dir, parsed.target, meta.sha);
            defer allocator.free(snap_dir);
            try hf_hub.ensureDirPath(io, snap_dir);

            if (meta.findFile("config.json") != null) {
                _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, "config.json", token, endpoint, out);
            }
            if (meta.findFile("generation_config.json") != null) {
                _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, "generation_config.json", token, endpoint, out);
            }
            if (opts.tokenizer_override == null and meta.findFile("tokenizer.json") != null) {
                _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, "tokenizer.json", token, endpoint, out);
            }

            const pack_path = if (opts.pack_file_override) |pf|
                try allocator.dupe(u8, pf)
            else
                try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{snap_dir});
            defer allocator.free(pack_path);

            if (!canOpenPack(allocator, pack_path)) {
                if (meta.findPrebuiltHix2Pack()) |prebuilt| {
                    try out.print("[hf] downloading prebuilt pack '{s}'...\n", .{prebuilt.rfilename});
                    try out.flush();
                    try hf_hub.downloadRepoFile(allocator, io, meta.repo_id, meta.sha, prebuilt, pack_path, token, endpoint, out);
                } else {
                    const cfg_info_pre = try readConfigMetadataInDirOrPack(allocator, io, snap_dir, null);
                    _ = cfg_info_pre;

                    if (meta.findFile("model.safetensors.index.json") != null) {
                        _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, "model.safetensors.index.json", token, endpoint, out);
                        const idx_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{snap_dir});
                        defer allocator.free(idx_path);
                        const idx_bytes = try std.Io.Dir.cwd().readFileAlloc(io, idx_path, allocator, .limited(32 * 1024 * 1024));
                        defer allocator.free(idx_bytes);
                        const shards = try extractWeightMapFiles(allocator, idx_bytes);
                        defer {
                            for (shards) |s| allocator.free(s);
                            allocator.free(shards);
                        }
                        for (shards) |shard_name| {
                            if (!try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, shard_name, token, endpoint, out)) {
                                return error.MissingRemoteShard;
                            }
                        }
                    } else if (meta.findFile("model.safetensors") != null) {
                        _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, "model.safetensors", token, endpoint, out);
                    } else {
                        return error.MissingModelWeights;
                    }

                    if (meta.findFile("mtp.safetensors") != null) {
                        _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, "mtp.safetensors", token, endpoint, out);
                    }
                    if (meta.findFile("model-vision.safetensors") != null) {
                        _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, "model-vision.safetensors", token, endpoint, out);
                    }
                }
            }

            try hf_hub.writeCachedRevisionSha(allocator, io, cache_dir, parsed.target, rev, meta.sha);
            return try prepareDirPack(allocator, io, snap_dir, opts, parsed.target, out);
        },
    }
}

/// Validates HF Hub HTTPS resolution + `config.json` validation without downloading multi-GB shards.
pub fn runHfSelfTest(
    allocator: std.mem.Allocator,
    io: std.Io,
    environ: *const std.process.Environ.Map,
    raw_spec: []const u8,
    revision_override: ?[]const u8,
    token_override: ?[]const u8,
    cache_dir_override: ?[]const u8,
    offline: bool,
    out: anytype,
) !void {
    const parsed = try hf_hub.parseModelSpec(io, raw_spec);
    if (parsed.kind != .hf_repo) return error.ExpectedHfRepo;
    const rev = parsed.inline_revision orelse revision_override orelse hf_hub.DEFAULT_REVISION;
    const cache_dir = try hf_hub.resolveCacheDir(allocator, io, cache_dir_override, environ);
    defer allocator.free(cache_dir);

    if (offline) {
        const cached_sha = (try hf_hub.readCachedRevisionSha(allocator, io, cache_dir, parsed.target, rev)) orelse
            return error.OfflineCacheMiss;
        defer allocator.free(cached_sha);
        const snap_dir = try hf_hub.snapshotDirPath(allocator, cache_dir, parsed.target, cached_sha);
        defer allocator.free(snap_dir);
        const cfg_info = (try model_config.loadFromDir(allocator, io, snap_dir)) orelse return error.OfflineCacheMiss;
        try cfg_info.validateKernelSupport();
        try out.print(
            "[PASS] hf_hub_resolve (offline): repo={s} sha={s} hidden={d} layers={d} experts={d} eos={any} cache={s}\n",
            .{
                parsed.target,
                cached_sha,
                cfg_info.hidden_size,
                cfg_info.num_hidden_layers,
                cfg_info.n_routed_experts,
                cfg_info.eos_token_id,
                cache_dir,
            },
        );
        try out.flush();
        return;
    }

    const endpoint = hf_hub.resolveHfEndpoint(environ);
    const token = try hf_hub.resolveHfToken(allocator, io, token_override, environ);
    defer if (token) |t| allocator.free(t);

    var meta = try hf_hub.fetchRepoMeta(allocator, io, parsed.target, rev, token, endpoint);
    defer meta.deinit();

    var total_bytes: u64 = 0;
    for (meta.files) |f| total_bytes += f.size;

    const snap_dir = try hf_hub.snapshotDirPath(allocator, cache_dir, parsed.target, meta.sha);
    defer allocator.free(snap_dir);
    try hf_hub.ensureDirPath(io, snap_dir);

    var cfg_info: model_config.ModelConfig = .{};
    if (meta.findFile("config.json") != null) {
        _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, "config.json", token, endpoint, out);
        cfg_info = try readConfigMetadataInDirOrPack(allocator, io, snap_dir, null);
    }

    try out.print(
        "[PASS] hf_hub_resolve: repo={s} sha={s} files={d} total_mib={d} hidden={d} layers={d} experts={d} eos={any} cache={s}\n",
        .{
            parsed.target,
            meta.sha,
            meta.files.len,
            total_bytes / (1024 * 1024),
            cfg_info.hidden_size,
            cfg_info.num_hidden_layers,
            cfg_info.n_routed_experts,
            cfg_info.eos_token_id,
            cache_dir,
        },
    );
    try out.flush();
}

test "model_resolver validates Inkling-2-Mini config via model_config" {
    const good =
        \\{
        \\  "architectures": ["Inkling2LoopForConditionalGeneration"],
        \\  "model_type": "inkling2_loop",
        \\  "eos_token_id": 200006,
        \\  "quantization_config": {"quant_method": "hi2", "version": "4.1"},
        \\  "text_config": {"hidden_size": 2304, "num_hidden_layers": 24, "n_routed_experts": 128, "unpadded_vocab_size": 200058}
        \\}
    ;
    const info = try model_config.parseConfigJson(std.testing.allocator, good);
    try info.validateKernelSupport();
    try std.testing.expectEqual(@as(?u32, 200006), info.eos_token_id);
    try std.testing.expectEqual(@as(u32, 2304), info.hidden_size);
    try std.testing.expectEqual(@as(u32, 24), info.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 128), info.n_routed_experts);
    try std.testing.expectEqual(@as(u32, 200058), info.vocab_size);
}

test "extractWeightMapFiles deduplicates safetensors shard filenames" {
    const idx =
        \\{
        \\  "weight_map": {
        \\    "a": "model-00001-of-00002.safetensors",
        \\    "b": "model-00001-of-00002.safetensors",
        \\    "c": "model-00002-of-00002.safetensors"
        \\  }
        \\}
    ;
    const shards = try extractWeightMapFiles(std.testing.allocator, idx);
    defer {
        for (shards) |s| std.testing.allocator.free(s);
        std.testing.allocator.free(shards);
    }
    try std.testing.expectEqual(@as(usize, 2), shards.len);
}

test "pruneSafetensorsInDir deletes only safetensors and keeps pack, json, npy" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "/tmp/hix2_test_prune_dir";
    _ = linux.unlink("/tmp/hix2_test_prune_dir/model.hix2pack");
    _ = linux.unlink("/tmp/hix2_test_prune_dir/model-00001-of-00001.safetensors");
    _ = linux.unlink("/tmp/hix2_test_prune_dir/mtp.safetensors");
    _ = linux.unlink("/tmp/hix2_test_prune_dir/config.json");
    _ = linux.unlink("/tmp/hix2_test_prune_dir/tokenizer.json");
    _ = linux.unlink("/tmp/hix2_test_prune_dir/draft.npy");
    try hf_hub.ensureDirPath(io, dir_path);

    const pack_path = "/tmp/hix2_test_prune_dir/model.hix2pack";
    const dummy = [_]u8{ 1, 2, 3, 4 };
    const meta = hix2pack.ModelMeta{ .vocab_size = 4 };
    const items = [_]hix2pack.PackWriteItem{
        .{ .name = "t", .dtype = .u8, .shape = &.{4}, .data = &dummy },
    };
    _ = try hix2pack.writePackFile(allocator, pack_path, meta, &items);

    const files = [_]struct { p: []const u8, content: []const u8 }{
        .{ .p = "/tmp/hix2_test_prune_dir/model-00001-of-00001.safetensors", .content = "12345678" },
        .{ .p = "/tmp/hix2_test_prune_dir/mtp.safetensors", .content = "abcd" },
        .{ .p = "/tmp/hix2_test_prune_dir/config.json", .content = "{}" },
        .{ .p = "/tmp/hix2_test_prune_dir/tokenizer.json", .content = "{}" },
        .{ .p = "/tmp/hix2_test_prune_dir/draft.npy", .content = "npy" },
    };
    for (files) |f| {
        const pz = try allocator.allocSentinel(u8, f.p.len, 0);
        defer allocator.free(pz);
        @memcpy(pz, f.p);
        const fd_rc = linux.open(pz.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
        if (linux.errno(fd_rc) != .SUCCESS) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(fd_rc);
        _ = linux.write(fd, f.content.ptr, f.content.len);
        _ = linux.close(fd);
    }

    const st = try pruneSafetensorsInDir(allocator, io, dir_path, pack_path);
    try std.testing.expectEqual(@as(usize, 2), st.files_removed);
    try std.testing.expectEqual(@as(u64, 12), st.bytes_freed);
    try std.testing.expect(pathExists(io, pack_path));
    try std.testing.expect(pathExists(io, "/tmp/hix2_test_prune_dir/config.json"));
    try std.testing.expect(pathExists(io, "/tmp/hix2_test_prune_dir/tokenizer.json"));
    try std.testing.expect(pathExists(io, "/tmp/hix2_test_prune_dir/draft.npy"));
    try std.testing.expect(!pathExists(io, "/tmp/hix2_test_prune_dir/model-00001-of-00001.safetensors"));
    try std.testing.expect(!pathExists(io, "/tmp/hix2_test_prune_dir/mtp.safetensors"));

    _ = linux.unlink(pack_path);
    _ = linux.unlink("/tmp/hix2_test_prune_dir/config.json");
    _ = linux.unlink("/tmp/hix2_test_prune_dir/tokenizer.json");
    _ = linux.unlink("/tmp/hix2_test_prune_dir/draft.npy");
}

test "runHfSelfTest offline uses local cache without network and fails on cache miss" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const util = @import("util");

    const tmp_cache = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_hf_offline_ut");
    defer {
        if (allocator.allocSentinel(u8, tmp_cache.len, 0)) |dz| {
            @memcpy(dz, tmp_cache);
            _ = linux.rmdir(dz.ptr);
            allocator.free(dz);
        } else |_| {}
        allocator.free(tmp_cache);
    }

    var env_map = std.process.Environ.Map.init(allocator);
    defer env_map.deinit();
    var out_buf: [1024]u8 = undefined;
    var ow = std.Io.Writer.fixed(&out_buf);

    try std.testing.expectError(
        error.OfflineCacheMiss,
        runHfSelfTest(allocator, io, &env_map, "BlivionIaG/TestOfflineRepo", null, null, tmp_cache, true, &ow),
    );

    const sha = "0123456789abcdef0123456789abcdef01234567";
    try hf_hub.writeCachedRevisionSha(allocator, io, tmp_cache, "BlivionIaG/TestOfflineRepo", "main", sha);
    const snap_dir = try hf_hub.snapshotDirPath(allocator, tmp_cache, "BlivionIaG/TestOfflineRepo", sha);
    defer allocator.free(snap_dir);
    try hf_hub.ensureDirPath(io, snap_dir);

    // Ref cached but snapshot directory has no config.json -> must fail with OfflineCacheMiss
    try std.testing.expectError(
        error.OfflineCacheMiss,
        runHfSelfTest(allocator, io, &env_map, "BlivionIaG/TestOfflineRepo", null, null, tmp_cache, true, &ow),
    );

    const cfg_path = try std.fmt.allocPrintSentinel(allocator, "{s}/config.json", .{snap_dir}, 0);
    defer allocator.free(cfg_path);
    const cfg_body =
        \\{"architectures":["Inkling2LoopForConditionalGeneration"],"model_type":"inkling2_loop","hidden_size":2304,"num_hidden_layers":24,"n_routed_experts":128,"unpadded_vocab_size":200058}
    ;
    const rc = linux.open(cfg_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o600);
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(rc));
    const fd: linux.fd_t = @intCast(rc);
    _ = linux.write(fd, cfg_body.ptr, cfg_body.len);
    _ = linux.close(fd);
    defer {
        _ = linux.unlink(cfg_path.ptr);
        if (std.fmt.allocPrintSentinel(allocator, "{s}/hub/models--BlivionIaG--TestOfflineRepo/refs/main", .{tmp_cache}, 0)) |rp| {
            _ = linux.unlink(rp.ptr);
            allocator.free(rp);
        } else |_| {}
        const snap_z = allocator.allocSentinel(u8, snap_dir.len, 0) catch null;
        if (snap_z) |sz| {
            @memcpy(sz, snap_dir);
            _ = linux.rmdir(sz.ptr);
            allocator.free(sz);
        }
        inline for (.{ "hub/models--BlivionIaG--TestOfflineRepo/snapshots", "hub/models--BlivionIaG--TestOfflineRepo/refs", "hub/models--BlivionIaG--TestOfflineRepo", "hub" }) |rel| {
            if (std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ tmp_cache, rel }, 0)) |dp| {
                _ = linux.rmdir(dp.ptr);
                allocator.free(dp);
            } else |_| {}
        }
    }

    try runHfSelfTest(allocator, io, &env_map, "BlivionIaG/TestOfflineRepo", null, null, tmp_cache, true, &ow);
}
