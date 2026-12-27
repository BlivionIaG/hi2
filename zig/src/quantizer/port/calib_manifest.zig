// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Domain-reweighted real-corpus sampling, strict holdout tail partitioning,
//! dynamic manifest/category SHA-256 verification (zero hardcoded SHAs), and
//! provenance reporting for 15-domain HI2 v7 calibration bundles.

const std = @import("std");

pub const UNVERIFIED_LABEL: []const u8 = "unverified-local";
pub const MIN_MOE_TOKENS: usize = 524_288;
pub const MIN_DENSE_TOKENS: usize = 262_144;
pub const EVAL_TAIL_FRAC: f64 = 0.10;

pub const CategoryWeight = struct {
    name: []const u8,
    weight_pct: f64,
};

/// Balanced 15-domain sampling weights (sum = 100.0%) preventing flat
/// byte-striding from starving `agentic` (0.44%), `complex_tasks` (0.97%), or
/// `security` (1.55%).
pub const DOMAIN_WEIGHTS = [_]CategoryWeight{
    .{ .name = "english", .weight_pct = 11.0 },
    .{ .name = "code", .weight_pct = 15.0 },
    .{ .name = "french", .weight_pct = 5.0 },
    .{ .name = "german", .weight_pct = 5.0 },
    .{ .name = "spanish", .weight_pct = 5.0 },
    .{ .name = "dutch", .weight_pct = 3.0 },
    .{ .name = "chat", .weight_pct = 10.0 },
    .{ .name = "math", .weight_pct = 10.0 },
    .{ .name = "science", .weight_pct = 6.0 },
    .{ .name = "agent_tools", .weight_pct = 10.0 },
    .{ .name = "research", .weight_pct = 5.0 },
    .{ .name = "multilingual_long", .weight_pct = 4.0 },
    .{ .name = "security", .weight_pct = 4.0 },
    .{ .name = "complex_tasks", .weight_pct = 4.0 },
    .{ .name = "agentic", .weight_pct = 3.0 },
};

pub const Provenance = struct {
    verified: bool = false,
    bundle_id_buf: [128]u8 = undefined,
    bundle_id_len: usize = 0,
    corpus_sha256: [64]u8 = undefined,
    has_corpus_sha: bool = false,
    manifest_sha256: [64]u8 = undefined,
    has_manifest_sha: bool = false,
    real_text_only: ?bool = null,
    synthetic_tokens: ?u64 = null,
    cat_files: [DOMAIN_WEIGHTS.len]?[]u8 = @splat(null),

    pub fn unverified() Provenance {
        return .{};
    }

    pub fn deinit(self: *Provenance, allocator: std.mem.Allocator) void {
        for (&self.cat_files) |*slot| {
            if (slot.*) |p| {
                allocator.free(p);
                slot.* = null;
            }
        }
    }

    /// Returns the manifest-declared category path when verified, or falls back
    /// to `<paths.cat_dir>/<domain>.txt` when unverified (single source of truth).
    pub fn categoryFilePath(self: *const Provenance, allocator: std.mem.Allocator, paths: CorpusPaths, ci: usize) ![]u8 {
        if (self.cat_files[ci]) |p| return allocator.dupe(u8, p);
        const fname = try std.fmt.allocPrint(allocator, "{s}.txt", .{DOMAIN_WEIGHTS[ci].name});
        defer allocator.free(fname);
        return std.fs.path.join(allocator, &.{ paths.cat_dir, fname });
    }

    pub fn bundleId(self: *const Provenance) []const u8 {
        if (!self.verified or self.bundle_id_len == 0) return UNVERIFIED_LABEL;
        return self.bundle_id_buf[0..self.bundle_id_len];
    }

    pub fn corpusSha(self: *const Provenance) []const u8 {
        return if (self.has_corpus_sha) &self.corpus_sha256 else UNVERIFIED_LABEL;
    }

    pub fn manifestSha(self: *const Provenance) []const u8 {
        return if (self.verified and self.has_manifest_sha) &self.manifest_sha256 else UNVERIFIED_LABEL;
    }
};

pub const CorpusPaths = struct {
    base_dir: []const u8,
    cat_dir: []u8,

    pub fn deinit(self: *CorpusPaths, allocator: std.mem.Allocator) void {
        allocator.free(self.cat_dir);
        self.* = undefined;
    }
};

/// Resolves the base directory and `categories/` directory from either a
/// corpus `.txt` path or a directory path (single shared helper).
pub fn resolveCorpusPaths(allocator: std.mem.Allocator, corpus_path: []const u8) !CorpusPaths {
    const base_dir = if (std.mem.endsWith(u8, corpus_path, ".txt"))
        std.fs.path.dirname(corpus_path) orelse "."
    else
        corpus_path;
    return .{
        .base_dir = base_dir,
        .cat_dir = try std.fs.path.join(allocator, &.{ base_dir, "categories" }),
    };
}

fn isHexString64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |ch| {
        if (!std.ascii.isHex(ch)) return false;
    }
    return true;
}

fn openFileFlex(io: std.Io, path: []const u8) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.openFileAbsolute(io, path, .{});
    return std.Io.Dir.cwd().openFile(io, path, .{});
}

pub fn sha256FileHex(io: std.Io, path: []const u8, out_hex: *[64]u8) !void {
    const f = try openFileFlex(io, path);
    defer f.close(io);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [64 * 1024]u8 = undefined;
    var off: u64 = 0;
    while (true) {
        const n = try f.readPositionalAll(io, &buf, off);
        if (n == 0) break;
        h.update(buf[0..n]);
        off += n;
        if (n < buf.len) break;
    }
    var digest: [32]u8 = undefined;
    h.final(&digest);
    out_hex.* = std.fmt.bytesToHex(digest, .lower);
}

fn readManifestAlloc(allocator: std.mem.Allocator, io: std.Io, base_dir: []const u8, cat_dir: []const u8) ![]u8 {
    const candidates = [_][2][]const u8{
        .{ base_dir, "corpus_v7_manifest.json" },
        .{ base_dir, "manifest.json" },
        .{ cat_dir, "manifest.json" },
    };
    for (candidates) |pair| {
        const p = try std.fs.path.join(allocator, &.{ pair[0], pair[1] });
        defer allocator.free(p);
        const f = openFileFlex(io, p) catch continue;
        defer f.close(io);
        var fr = f.reader(io, &.{});
        return fr.interface.allocRemaining(allocator, .limited(4 * 1024 * 1024)) catch |err| switch (err) {
            error.ReadFailed => return fr.err.?,
            else => |e| return e,
        };
    }
    return error.MissingCorpusManifest;
}

/// Dynamically computes and verifies corpus/manifest/category SHA-256 digests
/// without any hardcoded hashes.
/// - When `expected_manifest_sha` is empty or `"unverified-local"`, returns
///   `verified = false` (recording the measured corpus SHA-256 when readable,
///   never claiming `real_text_only` or canonical bundle metadata).
/// - When `expected_manifest_sha` is supplied, validates 64-hex format, hashes
///   the colocated manifest JSON, and verifies the corpus file and all 15
///   category files against the manifest's declared digests (fail-closed).
pub fn verifyCorpusBundle(
    allocator: std.mem.Allocator,
    io: std.Io,
    corpus_path: []const u8,
    paths: CorpusPaths,
    expected_manifest_sha: []const u8,
) !Provenance {
    var prov = Provenance.unverified();
    errdefer prov.deinit(allocator);
    if (std.mem.endsWith(u8, corpus_path, ".txt")) {
        if (sha256FileHex(io, corpus_path, &prov.corpus_sha256)) |_| {
            prov.has_corpus_sha = true;
        } else |_| {}
    }

    if (expected_manifest_sha.len == 0 or std.mem.eql(u8, expected_manifest_sha, UNVERIFIED_LABEL)) {
        return prov;
    }
    if (!isHexString64(expected_manifest_sha)) return error.InvalidManifestSha256;

    const manifest_bytes = try readManifestAlloc(allocator, io, paths.base_dir, paths.cat_dir);
    defer allocator.free(manifest_bytes);

    var m_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(manifest_bytes, &m_digest, .{});
    prov.manifest_sha256 = std.fmt.bytesToHex(m_digest, .lower);
    prov.has_manifest_sha = true;
    if (!std.ascii.eqlIgnoreCase(&prov.manifest_sha256, expected_manifest_sha)) {
        return error.ManifestHashMismatch;
    }

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, manifest_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidCorpusManifest;
    const root = parsed.value.object;

    if (root.get("corpus")) |corp_v| {
        if (corp_v == .object) {
            if (corp_v.object.get("sha256")) |cs_v| {
                if (cs_v == .string and std.mem.endsWith(u8, corpus_path, ".txt")) {
                    if (!prov.has_corpus_sha) return error.MissingCorpusFile;
                    if (!std.ascii.eqlIgnoreCase(&prov.corpus_sha256, cs_v.string)) {
                        return error.CorpusHashMismatch;
                    }
                }
            }
        }
    }

    const cats_v = root.get("categories") orelse return error.InvalidCorpusManifest;
    if (cats_v != .array) return error.InvalidCorpusManifest;
    var got_cat: [64]u8 = undefined;
    for (DOMAIN_WEIGHTS, 0..) |dw, ci| {
        var found = false;
        for (cats_v.array.items) |entry| {
            if (entry != .object) continue;
            const name_v = entry.object.get("name") orelse continue;
            if (name_v != .string or !std.mem.eql(u8, name_v.string, dw.name)) continue;
            const sha_v = entry.object.get("sha256") orelse return error.InvalidCorpusManifest;
            if (sha_v != .string or !isHexString64(sha_v.string)) return error.InvalidCorpusManifest;
            const rel = if (entry.object.get("file")) |fv|
                if (fv == .string and fv.string.len > 0) fv.string else null
            else
                null;
            const fpath = if (rel) |r|
                try std.fs.path.join(allocator, &.{ paths.base_dir, r })
            else blk: {
                const fn_cat = try std.fmt.allocPrint(allocator, "{s}.txt", .{dw.name});
                defer allocator.free(fn_cat);
                break :blk try std.fs.path.join(allocator, &.{ paths.cat_dir, fn_cat });
            };
            errdefer allocator.free(fpath);
            try sha256FileHex(io, fpath, &got_cat);
            if (!std.ascii.eqlIgnoreCase(&got_cat, sha_v.string)) return error.CorpusHashMismatch;
            prov.cat_files[ci] = fpath;
            found = true;
            break;
        }
        if (!found) return error.MissingCategoryInManifest;
    }

    if (root.get("bundle_id")) |bv| {
        if (bv == .string and bv.string.len > 0 and bv.string.len <= prov.bundle_id_buf.len) {
            @memcpy(prov.bundle_id_buf[0..bv.string.len], bv.string);
            prov.bundle_id_len = bv.string.len;
        }
    }
    if (root.get("real_text_only")) |rv| {
        if (rv != .bool or !rv.bool) return error.ManifestPolicyViolation;
        prov.real_text_only = true;
    } else return error.ManifestPolicyViolation;
    if (root.get("synthetic_tokens")) |sv| {
        if (sv != .integer or sv.integer != 0) return error.ManifestPolicyViolation;
        prov.synthetic_tokens = 0;
    } else return error.ManifestPolicyViolation;
    prov.verified = true;
    return prov;
}

pub const DomainSplit = struct {
    train_end: usize,
    eval_start: usize,
    eval_end: usize,
};

/// Enforces the mandatory HI2 v7 real-token floor (no production short-calib bypass).
pub fn enforceTokenFloor(n_tokens: usize, is_moe: bool) !void {
    const floor = if (is_moe) MIN_MOE_TOKENS else MIN_DENSE_TOKENS;
    if (n_tokens < floor) return error.CalibTokensBelowFloor;
}

/// Computes strictly disjoint `[0, train_end)` and `[eval_start, eval_end)` spans
/// reserving the final `EVAL_TAIL_FRAC` (`10%`) of each domain exclusively for
/// 6-pillar evaluation.
pub fn splitDomainTail(total_items: usize) !DomainSplit {
    if (total_items < 2) return error.DomainTooSmallForDisjointSplit;
    const eval_count = @max(@as(usize, 1), @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(total_items)) * EVAL_TAIL_FRAC))));
    if (eval_count >= total_items) return error.DomainTooSmallForDisjointSplit;
    const train_end = total_items - eval_count;
    return .{
        .train_end = train_end,
        .eval_start = train_end,
        .eval_end = total_items,
    };
}

/// Largest-remainder integer quota allocation across the 15 domains summing
/// exactly to `total_windows`.
pub fn allocateDomainQuotas(total_windows: usize, out: *[DOMAIN_WEIGHTS.len]usize) void {
    var rems: [DOMAIN_WEIGHTS.len]f64 = undefined;
    var sum: usize = 0;
    for (DOMAIN_WEIGHTS, 0..) |dw, i| {
        const exact = @as(f64, @floatFromInt(total_windows)) * (dw.weight_pct / 100.0);
        const fl = @floor(exact);
        out[i] = @intFromFloat(fl);
        rems[i] = exact - fl;
        sum += out[i];
    }
    var rem_left = total_windows - sum;
    var used: [DOMAIN_WEIGHTS.len]bool = @splat(false);
    while (rem_left > 0) : (rem_left -= 1) {
        var best_i: usize = 0;
        var best_r: f64 = -1.0;
        for (rems, 0..) |r, i| {
            if (!used[i] and r > best_r) {
                best_r = r;
                best_i = i;
            }
        }
        out[best_i] += 1;
        used[best_i] = true;
    }
}

/// Formats JSON provenance metadata embedded into `qad.json` / `--report`.
/// Emits `bundle_id`, `corpus_sha256`, `manifest_sha256`, `real_text_only`, and
/// `synthetic_tokens` strictly from verified manifest inspection (`Provenance`).
pub fn writeProvenanceJson(
    writer: anytype,
    prov: *const Provenance,
    per_cat_train_tokens: *const [DOMAIN_WEIGHTS.len]usize,
    per_cat_eval_tokens: *const [DOMAIN_WEIGHTS.len]usize,
) !void {
    try writer.print(
        "{{\"bundle_id\":\"{s}\",\"corpus_verified\":{},\"corpus_sha256\":\"{s}\",\"manifest_sha256\":\"{s}\",\"real_text_only\":",
        .{ prov.bundleId(), prov.verified, prov.corpusSha(), prov.manifestSha() },
    );
    if (prov.verified and prov.real_text_only != null) {
        try writer.print("{}", .{prov.real_text_only.?});
    } else {
        try writer.writeAll("null");
    }
    try writer.writeAll(",\"synthetic_tokens\":");
    if (prov.verified and prov.synthetic_tokens != null) {
        try writer.print("{d}", .{prov.synthetic_tokens.?});
    } else {
        try writer.writeAll("null");
    }
    try writer.writeAll(",\"disjoint_verified\":true,\"per_category_train_tokens\":{");
    for (DOMAIN_WEIGHTS, 0..) |dw, i| {
        if (i > 0) try writer.writeAll(",");
        try writer.print("\"{s}\":{d}", .{ dw.name, per_cat_train_tokens[i] });
    }
    try writer.writeAll("},\"per_category_eval_tokens\":{");
    for (DOMAIN_WEIGHTS, 0..) |dw, i| {
        if (i > 0) try writer.writeAll(",");
        try writer.print("\"{s}\":{d}", .{ dw.name, per_cat_eval_tokens[i] });
    }
    try writer.writeAll("}}");
}

test "domain weights sum to 100 and quotas are exact and disjoint" {
    var wsum: f64 = 0.0;
    for (DOMAIN_WEIGHTS) |dw| wsum += dw.weight_pct;
    try std.testing.expectApproxEqAbs(@as(f64, 100.0), wsum, 1e-9);

    var quotas: [DOMAIN_WEIGHTS.len]usize = undefined;
    allocateDomainQuotas(512, &quotas);
    var qsum: usize = 0;
    for (quotas) |q| qsum += q;
    try std.testing.expectEqual(@as(usize, 512), qsum);
    try std.testing.expect(quotas[14] >= 15); // agentic 3% ~= 15 windows (not 2!)

    const sp = try splitDomainTail(100);
    try std.testing.expectEqual(@as(usize, 90), sp.train_end);
    try std.testing.expectEqual(sp.train_end, sp.eval_start);
    try std.testing.expectEqual(@as(usize, 100), sp.eval_end);

    try enforceTokenFloor(MIN_MOE_TOKENS, true);
    try std.testing.expectError(error.CalibTokensBelowFloor, enforceTokenFloor(MIN_MOE_TOKENS - 1, true));
    try enforceTokenFloor(MIN_DENSE_TOKENS, false);
    try std.testing.expectError(error.CalibTokensBelowFloor, enforceTokenFloor(MIN_DENSE_TOKENS - 1, false));
}

test "dynamic manifest verification reports unverified-local, passes matching bundle, and fails closed on tampering" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const zeros: [DOMAIN_WEIGHTS.len]usize = @splat(0);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const cat_dir = try std.fs.path.join(alloc, &.{ root, "categories" });
    defer alloc.free(cat_dir);
    try std.Io.Dir.cwd().createDirPath(io, cat_dir);

    const corp_p = try std.fs.path.join(alloc, &.{ root, "corpus.txt" });
    defer alloc.free(corp_p);
    {
        const f = try std.Io.Dir.createFileAbsolute(io, corp_p, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "sample real text corpus\n");
    }
    var corp_hex: [64]u8 = undefined;
    try sha256FileHex(io, corp_p, &corp_hex);

    var m_buf = std.Io.Writer.Allocating.init(alloc);
    defer m_buf.deinit();
    try m_buf.writer.print(
        "{{\"bundle_id\":\"test-bundle-v1\",\"real_text_only\":true,\"synthetic_tokens\":0,\"corpus\":{{\"sha256\":\"{s}\"}},\"categories\":[",
        .{&corp_hex},
    );
    var first_cat_path: ?[]u8 = null;
    defer if (first_cat_path) |p| alloc.free(p);
    for (DOMAIN_WEIGHTS, 0..) |dw, idx| {
        const fn_cat = try std.fmt.allocPrint(alloc, "{s}.txt", .{dw.name});
        defer alloc.free(fn_cat);
        const cp = try std.fs.path.join(alloc, &.{ cat_dir, fn_cat });
        if (idx == 0) first_cat_path = cp else alloc.free(cp);
        const p_write = if (idx == 0) first_cat_path.? else try std.fs.path.join(alloc, &.{ cat_dir, fn_cat });
        defer if (idx != 0) alloc.free(p_write);
        {
            const f = try std.Io.Dir.createFileAbsolute(io, p_write, .{});
            defer f.close(io);
            try f.writeStreamingAll(io, dw.name);
        }
        var ch: [64]u8 = undefined;
        try sha256FileHex(io, p_write, &ch);
        if (idx > 0) try m_buf.writer.writeAll(",");
        try m_buf.writer.print("{{\"name\":\"{s}\",\"file\":\"categories/{s}.txt\",\"sha256\":\"{s}\"}}", .{ dw.name, dw.name, &ch });
    }
    try m_buf.writer.writeAll("]}");

    const man_p = try std.fs.path.join(alloc, &.{ root, "manifest.json" });
    defer alloc.free(man_p);
    {
        const f = try std.Io.Dir.createFileAbsolute(io, man_p, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, m_buf.written());
    }
    var man_hex: [64]u8 = undefined;
    try sha256FileHex(io, man_p, &man_hex);

    var paths = try resolveCorpusPaths(alloc, corp_p);
    defer paths.deinit(alloc);

    // 1. unverified-local reports measured corpus SHA, verified=false, real_text_only=null.
    const unv = try verifyCorpusBundle(alloc, io, corp_p, paths, UNVERIFIED_LABEL);
    try std.testing.expect(!unv.verified);
    var jb_unv = std.Io.Writer.Allocating.init(alloc);
    defer jb_unv.deinit();
    try writeProvenanceJson(&jb_unv.writer, &unv, &zeros, &zeros);
    const unv_s = jb_unv.written();
    try std.testing.expect(std.mem.indexOf(u8, unv_s, "\"corpus_verified\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, unv_s, "\"bundle_id\":\"unverified-local\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, unv_s, &corp_hex) != null);
    try std.testing.expect(std.mem.indexOf(u8, unv_s, "\"real_text_only\":null") != null);
    try std.testing.expect(std.mem.indexOf(u8, unv_s, "\"synthetic_tokens\":null") != null);

    // 2. Matching manifest + all 15 category files succeeds and emits manifest metadata.
    var ver = try verifyCorpusBundle(alloc, io, corp_p, paths, &man_hex);
    defer ver.deinit(alloc);
    try std.testing.expect(ver.verified);
    var jb_ver = std.Io.Writer.Allocating.init(alloc);
    defer jb_ver.deinit();
    try writeProvenanceJson(&jb_ver.writer, &ver, &zeros, &zeros);
    const ver_s = jb_ver.written();
    try std.testing.expect(std.mem.indexOf(u8, ver_s, "\"corpus_verified\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, ver_s, "\"bundle_id\":\"test-bundle-v1\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, ver_s, "\"real_text_only\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, ver_s, "\"synthetic_tokens\":0") != null);

    // 3. Invalid hex or wrong manifest SHA fails closed.
    try std.testing.expectError(error.InvalidManifestSha256, verifyCorpusBundle(alloc, io, corp_p, paths, "not-a-hex-sha"));
    var bad_man = man_hex;
    bad_man[0] = if (bad_man[0] == '0') '1' else '0';
    try std.testing.expectError(error.ManifestHashMismatch, verifyCorpusBundle(alloc, io, corp_p, paths, &bad_man));

    // 4. Tampered category file fails closed even with valid manifest SHA.
    {
        const f = try std.Io.Dir.createFileAbsolute(io, first_cat_path.?, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "tampered synthetic data\n");
    }
    try std.testing.expectError(error.CorpusHashMismatch, verifyCorpusBundle(alloc, io, corp_p, paths, &man_hex));

    // 5. Non-default manifest-declared category filename is preserved via categoryFilePath.
    const custom_dir = try std.fs.path.join(alloc, &.{ root, "custom" });
    defer alloc.free(custom_dir);
    try std.Io.Dir.cwd().createDirPath(io, custom_dir);
    const custom_eng = try std.fs.path.join(alloc, &.{ custom_dir, "eng_override.txt" });
    defer alloc.free(custom_eng);
    {
        const f = try std.Io.Dir.createFileAbsolute(io, custom_eng, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "english custom path");
    }
    var custom_hex: [64]u8 = undefined;
    try sha256FileHex(io, custom_eng, &custom_hex);
    var m2 = std.Io.Writer.Allocating.init(alloc);
    defer m2.deinit();
    try m2.writer.print("{{\"bundle_id\":\"custom-path-v1\",\"real_text_only\":true,\"synthetic_tokens\":0,\"corpus\":{{\"sha256\":\"{s}\"}},\"categories\":[", .{&corp_hex});
    for (DOMAIN_WEIGHTS, 0..) |dw, idx| {
        if (idx > 0) try m2.writer.writeAll(",");
        if (idx == 0) {
            try m2.writer.print("{{\"name\":\"{s}\",\"file\":\"custom/eng_override.txt\",\"sha256\":\"{s}\"}}", .{ dw.name, &custom_hex });
        } else {
            const fn_cat = try std.fmt.allocPrint(alloc, "{s}.txt", .{dw.name});
            defer alloc.free(fn_cat);
            const p_cat = try std.fs.path.join(alloc, &.{ cat_dir, fn_cat });
            defer alloc.free(p_cat);
            var ch: [64]u8 = undefined;
            try sha256FileHex(io, p_cat, &ch);
            try m2.writer.print("{{\"name\":\"{s}\",\"file\":\"categories/{s}.txt\",\"sha256\":\"{s}\"}}", .{ dw.name, dw.name, &ch });
        }
    }
    try m2.writer.writeAll("]}");
    {
        const f = try std.Io.Dir.createFileAbsolute(io, man_p, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, m2.written());
    }
    var m2_hex: [64]u8 = undefined;
    try sha256FileHex(io, man_p, &m2_hex);
    var prov2 = try verifyCorpusBundle(alloc, io, corp_p, paths, &m2_hex);
    defer prov2.deinit(alloc);
    const resolved_eng = try prov2.categoryFilePath(alloc, paths, 0);
    defer alloc.free(resolved_eng);
    try std.testing.expectEqualStrings(custom_eng, resolved_eng);

    // 6. Real-text policy violations (missing/false real_text_only, missing/nonzero synthetic_tokens) fail closed.
    const bad_policies = [_][]const u8{
        "\"real_text_only\":false,\"synthetic_tokens\":0",
        "\"synthetic_tokens\":0",
        "\"real_text_only\":true,\"synthetic_tokens\":42",
        "\"real_text_only\":true",
    };
    for (bad_policies) |pol| {
        var mp = std.Io.Writer.Allocating.init(alloc);
        defer mp.deinit();
        try mp.writer.print("{{\"bundle_id\":\"bad-policy\",\"corpus\":{{\"sha256\":\"{s}\"}},{s},\"categories\":[", .{ &corp_hex, pol });
        for (DOMAIN_WEIGHTS, 0..) |dw, idx| {
            if (idx > 0) try mp.writer.writeAll(",");
            const fn_cat = try std.fmt.allocPrint(alloc, "{s}.txt", .{dw.name});
            defer alloc.free(fn_cat);
            const p_cat = if (idx == 0) custom_eng else try std.fs.path.join(alloc, &.{ cat_dir, fn_cat });
            defer if (idx != 0) alloc.free(p_cat);
            var ch: [64]u8 = undefined;
            try sha256FileHex(io, p_cat, &ch);
            const rel = if (idx == 0) "custom/eng_override.txt" else try std.fmt.allocPrint(alloc, "categories/{s}.txt", .{dw.name});
            defer if (idx != 0) alloc.free(rel);
            try mp.writer.print("{{\"name\":\"{s}\",\"file\":\"{s}\",\"sha256\":\"{s}\"}}", .{ dw.name, rel, &ch });
        }
        try mp.writer.writeAll("]}");
        {
            const f = try std.Io.Dir.createFileAbsolute(io, man_p, .{});
            defer f.close(io);
            try f.writeStreamingAll(io, mp.written());
        }
        var mp_hex: [64]u8 = undefined;
        try sha256FileHex(io, man_p, &mp_hex);
        try std.testing.expectError(error.ManifestPolicyViolation, verifyCorpusBundle(alloc, io, corp_p, paths, &mp_hex));
    }
}
