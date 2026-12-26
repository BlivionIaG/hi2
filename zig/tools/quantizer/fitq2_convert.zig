// SPDX-License-Identifier: Apache-2.0
// Attribution: FITQ 2.0 (Morrowmake/fitq, https://github.com/Morrowmake/fitq)
//! End-to-end native FITQ 2.0 converter CLI (`hi2-zig fitq2-convert`).
//! Supports BF16 / F16 / F32 single or sharded Hugging Face checkpoints
//! (dense `qwen3_5`, MoE `qwen4_exp` / `qwen4_moe`, generic `qwen3` / `llama`)
//! with optional `--hout <dir>` (upstream `.pt` ZIP `layerNNN.pt` OR raw `.bin`),
//! optional `--hin <dir>`, sensitivity `--budget-bpw`, Metal 4 acceleration, and
//! `+0 B` native FP32 `s_row` `--heal` refinement.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;
const sfp = @import("safetensors_portable");
const fq = @import("fitq2_quantize");
const fmt = fq.format;
const hess = fq.hessian;
const hout_mod = @import("fitq2_hout");

pub const ConvertOptions = struct {
    input_dir: []const u8,
    output_dir: []const u8,
    code: fmt.Code = .fq4,
    expert_code: ?fmt.Code = null,
    attn_code: ?fmt.Code = null,
    budget_bpw: ?f64 = null,
    hout_dir: ?[]const u8 = null,
    hin_dir: ?[]const u8 = null,
    rot_in: usize = 128,
    rot_out: usize = 1,
    starts: u32 = 1,
    keep: usize = 0,
    effort: []const u8 = "1x",
    damp: f64 = 0.01,
    damp_out: f64 = 0.01,
    shard_bytes: u64 = 4 * (1 << 30),
    heal: bool = false,
    heal_steps: usize = 2,
    energy_preserve: bool = true,
    use_metal: bool = true,
    seed: u64 = 0,
    snapshot: []const u8 = "2.0",
    max_layers: ?usize = null,
    allow_overwrite: bool = false,
    msl_path: ?[]const u8 = null,
};

fn usage() void {
    std.debug.print(
        \\Usage: hi2-zig fitq2-convert --input <dir> --output <dir> [options]
        \\  --code <fq0p5..fq6>      Default packed code (default: fq4)
        \\  --expert-code <fq..>     Override code for MoE routed experts
        \\  --attn-code <fq..>       Override code for attention projections
        \\  --budget-bpw <float>     Sensitivity-weighted mixed-precision target bpw
        \\  --hout <dir>             Upstream q35_hout (.pt ZIP) or raw .bin H_out dir
        \\  --hin <dir>              Optional H_in directory (H2HT .bin or .pt)
        \\  --rot-in <pow2|0|1>      Input Hadamard block size (default: 128)
        \\  --rot-out <pow2|1>       Output Hadamard block size (default: 1, max: 128)
        \\  --starts <1|2|4>         Cyclic multi-start count (default: 1)
        \\  --keep <N>               Beam width override (0 = per-code default)
        \\  --effort <1x|fast>       Effort preset (default: 1x)
        \\  --damp <f64>             Input Hessian relative damping (default: 0.01)
        \\  --damp-out <f64>         Output Hessian damping (default: 0.01)
        \\  --shard-gb <f64>         Shard size GiB (0 = single shard, default: 4)
        \\  --heal                   Enable +0 B native FP32 s_row healing pass
        \\  --heal-steps <N>         Max healing iterations (default: 2)
        \\  --no-metal               Force CPU reference backend
        \\  --msl <path>             Explicit path to fitq2_quantize.metal
        \\  --seed <u64>             RHT sign seed (default: 0)
        \\  --snapshot <2.0|2.0-dev> Manifest snapshot tag (default: 2.0)
        \\  --max-layers <N>         Convert only layers 0..N-1 (smoke testing)
        \\  --allow-overwrite        Allow overwriting an existing output dir
        \\
    , .{});
}

fn parseArgs(args: []const []const u8) !ConvertOptions {
    var input_opt: ?[]const u8 = null;
    var output_opt: ?[]const u8 = null;
    var opts: ConvertOptions = .{ .input_dir = "", .output_dir = "" };
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            usage();
            std.process.exit(0);
        } else if (std.mem.eql(u8, a, "--input") and i + 1 < args.len) {
            i += 1;
            input_opt = args[i];
        } else if (std.mem.eql(u8, a, "--output") and i + 1 < args.len) {
            i += 1;
            output_opt = args[i];
        } else if (std.mem.eql(u8, a, "--code") and i + 1 < args.len) {
            i += 1;
            opts.code = fmt.Code.parse(args[i]) orelse return error.InvalidCode;
        } else if (std.mem.eql(u8, a, "--expert-code") and i + 1 < args.len) {
            i += 1;
            opts.expert_code = fmt.Code.parse(args[i]) orelse return error.InvalidCode;
        } else if (std.mem.eql(u8, a, "--attn-code") and i + 1 < args.len) {
            i += 1;
            opts.attn_code = fmt.Code.parse(args[i]) orelse return error.InvalidCode;
        } else if (std.mem.eql(u8, a, "--budget-bpw") and i + 1 < args.len) {
            i += 1;
            opts.budget_bpw = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, a, "--hout") and i + 1 < args.len) {
            i += 1;
            opts.hout_dir = args[i];
        } else if (std.mem.eql(u8, a, "--hin") and i + 1 < args.len) {
            i += 1;
            opts.hin_dir = args[i];
        } else if (std.mem.eql(u8, a, "--rot-in") and i + 1 < args.len) {
            i += 1;
            opts.rot_in = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--rot-out") and i + 1 < args.len) {
            i += 1;
            opts.rot_out = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--starts") and i + 1 < args.len) {
            i += 1;
            opts.starts = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.starts != 1 and opts.starts != 2 and opts.starts != 4) return error.InvalidStarts;
        } else if (std.mem.eql(u8, a, "--keep") and i + 1 < args.len) {
            i += 1;
            opts.keep = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--effort") and i + 1 < args.len) {
            i += 1;
            opts.effort = args[i];
        } else if (std.mem.eql(u8, a, "--damp") and i + 1 < args.len) {
            i += 1;
            opts.damp = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, a, "--damp-out") and i + 1 < args.len) {
            i += 1;
            opts.damp_out = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, a, "--shard-gb") and i + 1 < args.len) {
            i += 1;
            const gb = try std.fmt.parseFloat(f64, args[i]);
            opts.shard_bytes = if (gb <= 0.0) 0 else @intFromFloat(gb * @as(f64, @floatFromInt(@as(u64, 1) << 30)));
        } else if (std.mem.eql(u8, a, "--heal")) {
            opts.heal = true;
        } else if (std.mem.eql(u8, a, "--heal-steps") and i + 1 < args.len) {
            i += 1;
            opts.heal_steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--no-metal")) {
            opts.use_metal = false;
        } else if (std.mem.eql(u8, a, "--msl") and i + 1 < args.len) {
            i += 1;
            opts.msl_path = args[i];
        } else if (std.mem.eql(u8, a, "--seed") and i + 1 < args.len) {
            i += 1;
            opts.seed = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, a, "--snapshot") and i + 1 < args.len) {
            i += 1;
            opts.snapshot = args[i];
        } else if (std.mem.eql(u8, a, "--max-layers") and i + 1 < args.len) {
            i += 1;
            opts.max_layers = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--allow-overwrite")) {
            opts.allow_overwrite = true;
        } else {
            std.debug.print("fitq2-convert: unknown argument '{s}'\n", .{a});
            return error.UnknownArg;
        }
    }
    opts.input_dir = input_opt orelse return error.MissingInput;
    opts.output_dir = output_opt orelse return error.MissingOutput;
    return opts;
}

const ModelInfo = struct {
    model_type: []u8,
    prefix: []const u8,
    config_raw: []u8,
    config_sha256: [64]u8,

    fn deinit(self: *ModelInfo, allocator: Allocator) void {
        allocator.free(self.model_type);
        allocator.free(self.config_raw);
    }

    fn metaNames(self: *const ModelInfo, allocator: Allocator) !fmt.MetaNames {
        return .{
            .embedding = try std.fmt.allocPrint(allocator, "{s}embed_tokens.weight", .{self.prefix}),
            .experts = "mlp.experts",
            .head = "lm_head.weight",
            .layers = try std.fmt.allocPrint(allocator, "{s}layers.", .{self.prefix}),
        };
    }
};

fn readModelInfo(allocator: Allocator, io: Io, input_dir: []const u8) !ModelInfo {
    const cfg_path = try std.fs.path.join(allocator, &.{ input_dir, "config.json" });
    defer allocator.free(cfg_path);
    const raw = try Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(64 << 20));
    errdefer allocator.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();
    const mt = if (parsed.value == .object)
        if (parsed.value.object.get("model_type")) |mv|
            if (mv == .string) mv.string else "unknown"
        else
            "unknown"
    else
        "unknown";
    const prefix: []const u8 = if (std.mem.eql(u8, mt, "qwen3_5") or
        std.mem.eql(u8, mt, "qwen4_exp") or
        std.mem.eql(u8, mt, "qwen4_moe"))
        "model.language_model."
    else
        "model.";
    var h = Sha256.init(.{});
    h.update(raw);
    const sha_hex = std.fmt.bytesToHex(h.finalResult(), .lower);
    return .{
        .model_type = try allocator.dupe(u8, mt),
        .prefix = prefix,
        .config_raw = raw,
        .config_sha256 = sha_hex,
    };
}

const SourceRef = struct {
    shard_idx: usize,
    meta: *const sfp.TensorMeta,
};

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn readTensorF32Slice(allocator: Allocator, sf: *const sfp.SafetensorsFile, tm: *const sfp.TensorMeta, elem_off: usize, count: usize) ![]f32 {
    const out = try allocator.alloc(f32, count);
    errdefer allocator.free(out);
    const raw = sf.data(tm);
    switch (tm.dtype) {
        .f32 => {
            for (0..count) |i| {
                const off = (elem_off + i) * 4;
                out[i] = @bitCast(std.mem.readInt(u32, raw[off..][0..4], .little));
            }
        },
        .bf16 => {
            for (0..count) |i| {
                const off = (elem_off + i) * 2;
                out[i] = bf16ToF32(std.mem.readInt(u16, raw[off..][0..2], .little));
            }
        },
        .f16 => {
            for (0..count) |i| {
                const off = (elem_off + i) * 2;
                const fv: f16 = @bitCast(std.mem.readInt(u16, raw[off..][0..2], .little));
                out[i] = @floatCast(fv);
            }
        },
        else => return error.UnsupportedDType,
    }
    return out;
}

const ParsedLayer = struct {
    layer: i64,
    local: []const u8,
};

fn parseLayerAndLocal(name: []const u8, prefix: []const u8) ?ParsedLayer {
    const lp = if (std.mem.startsWith(u8, name, prefix))
        name[prefix.len..]
    else if (std.mem.startsWith(u8, name, "model.language_model."))
        name["model.language_model.".len..]
    else if (std.mem.startsWith(u8, name, "model."))
        name["model.".len..]
    else
        return null;
    if (!std.mem.startsWith(u8, lp, "layers.")) return null;
    const rest = lp["layers.".len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const li = std.fmt.parseInt(i64, rest[0..dot], 10) catch return null;
    return .{ .layer = li, .local = rest[dot + 1 ..] };
}

fn isPackedLinearLocal(local: []const u8) bool {
    const suffixes = [_][]const u8{
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.indexer.index_qk_proj.weight",
        "linear_attn.in_proj_qkv.weight",
        "linear_attn.in_proj_z.weight",
        "linear_attn.out_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight",
        "ple.key_proj.weight",
        "ple.value_proj.weight",
    };
    for (suffixes) |s| if (std.mem.eql(u8, local, s)) return true;
    return false;
}

fn roleForLocal(local: []const u8) []const u8 {
    if (std.mem.startsWith(u8, local, "self_attn.indexer.")) return "indexer";
    if (std.mem.startsWith(u8, local, "self_attn.")) return "attn";
    if (std.mem.startsWith(u8, local, "linear_attn.")) return "linear_attn";
    if (std.mem.startsWith(u8, local, "mlp.shared_expert.")) return "shared";
    if (std.mem.startsWith(u8, local, "mlp.experts.")) return "experts";
    if (std.mem.startsWith(u8, local, "ple.")) return "ple_proj";
    if (std.mem.startsWith(u8, local, "mlp.")) return "mlp";
    return "exact_misc";
}

fn localStemNoWeight(local: []const u8) []const u8 {
    return if (std.mem.endsWith(u8, local, ".weight")) local[0 .. local.len - ".weight".len] else local;
}

fn isFusedMoeExpertLocal(local: []const u8) bool {
    const stem = localStemNoWeight(local);
    return std.mem.endsWith(u8, stem, "mlp.experts.gate_up_proj") or
        std.mem.endsWith(u8, stem, "mlp.experts.down_proj");
}

fn resolveMslPath(allocator: Allocator, io: Io, explicit: ?[]const u8) !?[:0]u8 {
    if (explicit) |p| return try allocator.dupeSentinel(u8, p, 0);
    const candidates = [_][]const u8{
        "kernels/metal/quant/fitq2_quantize.metal",
        "../../kernels/metal/quant/fitq2_quantize.metal",
        "zig/kernels/metal/quant/fitq2_quantize.metal",
    };
    for (candidates) |c| {
        if (Io.Dir.cwd().openFile(io, c, .{})) |f| {
            f.close(io);
            return try allocator.dupeSentinel(u8, c, 0);
        } else |_| {}
    }
    var dbuf: [std.fs.max_path_bytes]u8 = undefined;
    if (std.process.executableDirPath(io, &dbuf)) |dlen| {
        const rels = [_][]const u8{
            "../../../../kernels/metal/quant/fitq2_quantize.metal",
            "../../../kernels/metal/quant/fitq2_quantize.metal",
            "../../kernels/metal/quant/fitq2_quantize.metal",
        };
        for (rels) |r| {
            const p = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dbuf[0..dlen], r });
            defer allocator.free(p);
            if (Io.Dir.cwd().openFile(io, p, .{})) |f| {
                f.close(io);
                return try allocator.dupeSentinel(u8, p, 0);
            } else |_| {}
        }
    } else |_| {}
    return null;
}

fn openInputShards(allocator: Allocator, io: Io, input_dir: []const u8) ![]sfp.SafetensorsFile {
    const idx_path = try std.fs.path.join(allocator, &.{ input_dir, "model.safetensors.index.json" });
    defer allocator.free(idx_path);
    var shard_names: std.ArrayList([]u8) = .empty;
    defer {
        for (shard_names.items) |sn| allocator.free(sn);
        shard_names.deinit(allocator);
    }
    if (Io.Dir.cwd().readFileAlloc(io, idx_path, allocator, .limited(64 << 20))) |idx_bytes| {
        defer allocator.free(idx_bytes);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
        defer parsed.deinit();
        const wm = parsed.value.object.get("weight_map").?.object;
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer seen.deinit(allocator);
        var it = wm.iterator();
        while (it.next()) |e| {
            const sn = e.value_ptr.*.string;
            if (!seen.contains(sn)) {
                try seen.put(allocator, sn, {});
                try shard_names.append(allocator, try allocator.dupe(u8, sn));
            }
        }
        std.mem.sort([]u8, shard_names.items, {}, struct {
            fn less(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.less);
    } else |_| {
        try shard_names.append(allocator, try allocator.dupe(u8, "model.safetensors"));
    }

    const out = try allocator.alloc(sfp.SafetensorsFile, shard_names.items.len);
    var opened: usize = 0;
    errdefer {
        for (out[0..opened]) |*sf| sf.deinit();
        allocator.free(out);
    }
    for (shard_names.items, 0..) |sn, i| {
        const sp = try std.fs.path.join(allocator, &.{ input_dir, sn });
        defer allocator.free(sp);
        out[i] = try sfp.SafetensorsFile.open(allocator, io, sp);
        opened += 1;
    }
    return out;
}

fn identityHessian(allocator: Allocator, n: usize) ![]f64 {
    const h = try allocator.alloc(f64, n * n);
    @memset(h, 0.0);
    for (0..n) |i| h[i * n + i] = 1.0;
    return h;
}

fn copyOptionalMetaFiles(allocator: Allocator, io: Io, in_dir: []const u8, out_dir: []const u8) !void {
    const files = [_][]const u8{
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "vocab.txt",
        "merges.txt",
        "spiece.model",
        "generation_config.json",
        "chat_template.jinja",
        "processor_config.json",
        "preprocessor_config.json",
    };
    for (files) |fnm| {
        const src = try std.fs.path.join(allocator, &.{ in_dir, fnm });
        defer allocator.free(src);
        const data = Io.Dir.cwd().readFileAlloc(io, src, allocator, .limited(64 << 20)) catch continue;
        defer allocator.free(data);
        const dst = try std.fs.path.join(allocator, &.{ out_dir, fnm });
        defer allocator.free(dst);
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = dst, .data = data });
    }
}

pub fn convert(allocator: Allocator, io: Io, opts: ConvertOptions) !fmt.WriteReceipt {
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    var minfo = try readModelInfo(allocator, io, opts.input_dir);
    defer minfo.deinit(allocator);
    const meta_names = try minfo.metaNames(aa);

    const msl_z: ?[:0]u8 = if (opts.use_metal and fq.MetalCtx.isAvailable())
        try resolveMslPath(allocator, io, opts.msl_path)
    else
        null;
    defer if (msl_z) |p| allocator.free(p);
    const metal_ctx: ?fq.MetalCtx = if (msl_z) |p| .{ .msl_path = p } else null;
    defer if (metal_ctx != null) fq.MetalCtx.release();
    if (metal_ctx) |mc| {
        std.debug.print("[fitq2-convert] Metal 4 active: {s}\n", .{mc.msl_path});
    } else {
        std.debug.print("[fitq2-convert] CPU reference backend active\n", .{});
    }
    const t_start = std.Io.Clock.Timestamp.now(io, .awake);

    const shards = try openInputShards(allocator, io, opts.input_dir);
    defer {
        for (shards) |*sf| sf.deinit();
        allocator.free(shards);
    }

    var hout_reader: ?hout_mod.HoutReader = if (opts.hout_dir) |hd|
        try hout_mod.HoutReader.open(allocator, io, hd)
    else
        null;
    defer if (hout_reader) |*hr| hr.deinit();

    var hin_reader: ?hout_mod.HoutReader = if (opts.hin_dir) |hd|
        try hout_mod.HoutReader.open(allocator, io, hd)
    else
        null;
    defer if (hin_reader) |*hr| hr.deinit();

    // Collect all source tensor references sorted by name.
    var refs: std.ArrayList(SourceRef) = .empty;
    defer refs.deinit(allocator);
    for (shards, 0..) |*sf, si| {
        for (sf.tensors) |*tm| {
            try refs.append(allocator, .{ .shard_idx = si, .meta = tm });
        }
    }
    std.mem.sort(SourceRef, refs.items, {}, struct {
        fn less(_: void, a: SourceRef, b: SourceRef) bool {
            return std.mem.order(u8, a.meta.name, b.meta.name) == .lt;
        }
    }.less);

    // Optional sensitivity budget pass: collect metadata for packed candidates.
    var budget_codes: std.StringHashMapUnmanaged(fmt.Code) = .empty;
    defer budget_codes.deinit(allocator);
    if (opts.budget_bpw) |target_bpw| {
        var b_names: std.ArrayList([]const u8) = .empty;
        defer b_names.deinit(allocator);
        var b_items: std.ArrayList(hess.BudgetItem) = .empty;
        defer b_items.deinit(allocator);
        for (refs.items) |sr| {
            const tm = sr.meta;
            const pl = parseLayerAndLocal(tm.name, minfo.prefix) orelse continue;
            if (opts.max_layers) |ml| if (pl.layer >= @as(i64, @intCast(ml))) continue;
            if (tm.ndim == 2 and isPackedLinearLocal(pl.local) and tm.shape[0] % 16 == 0 and tm.shape[1] % 16 == 0) {
                try b_names.append(allocator, tm.name);
                const role = roleForLocal(pl.local);
                const sens: f64 = if (std.mem.eql(u8, role, "attn") or std.mem.eql(u8, role, "linear_attn")) 4.0 else 1.0;
                try b_items.append(allocator, .{
                    .numel = @as(u64, tm.shape[0]) * @as(u64, tm.shape[1]),
                    .sensitivity = sens,
                });
            } else if (tm.ndim == 3 and isFusedMoeExpertLocal(pl.local) and tm.shape[1] % 16 == 0 and tm.shape[2] % 16 == 0) {
                try b_names.append(allocator, tm.name);
                try b_items.append(allocator, .{
                    .numel = @as(u64, tm.shape[0]) * @as(u64, tm.shape[1]) * @as(u64, tm.shape[2]),
                    .sensitivity = 1.0,
                });
            }
        }
        if (b_items.items.len > 0) {
            const chosen = try hess.allocateBitBudget(allocator, b_items.items, target_bpw);
            defer allocator.free(chosen);
            for (b_names.items, chosen) |nm, cc| try budget_codes.put(allocator, nm, cc);
        }
    }

    var writer = try fmt.StreamingWriter.init(allocator, io, opts.output_dir, .{
        .snapshot = opts.snapshot,
        .model_type = minfo.model_type,
        .config_sha256 = minfo.config_sha256,
        .names = meta_names,
        .a8_block_size = fmt.default_a8_block_size,
        .shard_bytes = opts.shard_bytes,
        .split_groups = true,
        .allow_overwrite = opts.allow_overwrite,
    });
    defer writer.deinit();

    // Per-tensor scratch arena: freed after every tensor so conversion RAM stays bounded by --shard-gb.
    var t_arena: std.heap.ArenaAllocator = .init(allocator);
    defer t_arena.deinit();

    var cached_hout_layer: i64 = -1;
    var cached_hout: ?hout_mod.LayerHout = null;
    defer if (cached_hout) |*ch| ch.deinit();

    var cached_hin_layer: i64 = -1;
    var cached_hin: ?hout_mod.LayerHout = null;
    defer if (cached_hin) |*ch| ch.deinit();

    // Reusable grow-only quantizer scratch & layer-scoped H_in Cholesky cache (evicted on layer switch).
    var ws: fq.QuantWorkspace = .{};
    defer ws.deinit(allocator);
    const CachedPreIn = struct {
        h_in: []f64,
        pre: fq.PrecomputedIn,
        dead_cols: []usize = &.{},
        fn deinitEntry(self: *const @This(), alloc: Allocator) void {
            var pre = self.pre;
            pre.deinit(alloc);
            alloc.free(self.h_in);
            if (self.dead_cols.len > 0) alloc.free(self.dead_cols);
        }
    };
    var pre_in_layer: i64 = -1;
    var pre_in_cache: std.StringHashMapUnmanaged(CachedPreIn) = .empty;
    defer {
        var pit = pre_in_cache.iterator();
        while (pit.next()) |e| {
            allocator.free(e.key_ptr.*);
            e.value_ptr.deinitEntry(allocator);
        }
        pre_in_cache.deinit(allocator);
    }
    var cholesky_factored: usize = 0;
    var cholesky_reused: usize = 0;
    var max_layer_seen: i64 = -1;
    var saw_any_layer = false;

    for (refs.items) |sr| {
        defer _ = t_arena.reset(.free_all);
        const ta = t_arena.allocator();
        const tm = sr.meta;
        const sf = &shards[sr.shard_idx];
        const pl_opt = parseLayerAndLocal(tm.name, minfo.prefix);
        if (pl_opt) |pl| {
            if (opts.max_layers) |ml| if (pl.layer >= @as(i64, @intCast(ml))) continue;
            if (!saw_any_layer or pl.layer > max_layer_seen) {
                saw_any_layer = true;
                max_layer_seen = pl.layer;
            }
            if (pre_in_layer != pl.layer) {
                var pit = pre_in_cache.iterator();
                while (pit.next()) |e| {
                    allocator.free(e.key_ptr.*);
                    e.value_ptr.deinitEntry(allocator);
                }
                pre_in_cache.clearRetainingCapacity();
                pre_in_layer = pl.layer;
            }
        }
        const layer_idx: i64 = if (pl_opt) |pl| pl.layer else -1;

        // 1) Embedding table -> int8row (FP16 scale, unrotated; compatible with hix2 & FORMAT.md)
        if (tm.ndim == 2 and std.mem.endsWith(u8, tm.name, "embed_tokens.weight")) {
            const r_n = tm.shape[0];
            const k_n = tm.shape[1];
            const ef = try readTensorF32Slice(allocator, sf, tm, 0, r_n * k_n);
            defer allocator.free(ef);
            var i8r = try fq.quantizeInt8Row(allocator, ef, r_n, k_n);
            defer i8r.deinit(allocator);
            const parts = try ta.alloc(fmt.PartData, 2);
            parts[0] = .{ .logical = "scale", .st_name = try std.fmt.allocPrint(ta, "{s}.scales", .{tm.name}), .dtype = "F16", .shape = try ta.dupe(usize, &.{r_n}), .bytes = std.mem.sliceAsBytes(i8r.scales_f16), .force_align_256 = true };
            parts[1] = .{ .logical = "u8", .st_name = try std.fmt.allocPrint(ta, "{s}.q", .{tm.name}), .dtype = "U8", .shape = try ta.dupe(usize, &.{ r_n, k_n }), .bytes = i8r.u8_data, .force_align_256 = true };
            try writer.addEntry(.{
                .name = tm.name,
                .kind = .int8row,
                .layer = -1,
                .role = "embedding",
                .shape = tm.shapeSlice(),
                .group = "tables",
                .parts = parts,
            });
            continue;
        }

        // 2) LM head -> plain8 (FP32 s_row, omits sign_in when rot_in == 1 for hix2 compatibility)
        if (tm.ndim == 2 and std.mem.eql(u8, tm.name, "lm_head.weight")) {
            const r_n = tm.shape[0];
            const k_n = tm.shape[1];
            const wf = try readTensorF32Slice(allocator, sf, tm, 0, r_n * k_n);
            defer allocator.free(wf);
            var p8 = try fq.quantizePlain8(allocator, wf, r_n, k_n);
            defer p8.deinit(allocator);
            const parts = try ta.alloc(fmt.PartData, 2);
            parts[0] = .{ .logical = "s_row", .st_name = try std.fmt.allocPrint(ta, "{s}.s_row", .{tm.name}), .dtype = "F32", .shape = try ta.dupe(usize, &.{r_n}), .bytes = std.mem.sliceAsBytes(p8.s_row), .force_align_256 = true };
            parts[1] = .{ .logical = "u8", .st_name = try std.fmt.allocPrint(ta, "{s}.q", .{tm.name}), .dtype = "U8", .shape = try ta.dupe(usize, &.{ r_n, k_n }), .bytes = p8.u8_data, .force_align_256 = true };
            try writer.addEntry(.{
                .name = tm.name,
                .kind = .plain8,
                .layer = -1,
                .role = "head",
                .shape = tm.shapeSlice(),
                .group = "native",
                .rot_in = 1,
                .rot_out = 1,
                .parts = parts,
            });
            continue;
        }

        // 3) Stacked 3D MoE experts: mlp.experts.{gate_up_proj,down_proj}[.weight] [E, N, K]
        if (pl_opt != null and tm.ndim == 3 and
            isFusedMoeExpertLocal(pl_opt.?.local) and
            tm.shape[1] % 16 == 0 and tm.shape[2] % 16 == 0)
        {
            const pl = pl_opt.?;
            const expert_stem = localStemNoWeight(pl.local);
            const n_exp = tm.shape[0];
            const n_out = tm.shape[1];
            const k_in = tm.shape[2];
            const code = budget_codes.get(tm.name) orelse (opts.expert_code orelse opts.code);
            const rot_in: usize = if (opts.rot_in == 0) fmt.largestPow2Divisor(k_in, 16384) else fmt.largestPow2Divisor(k_in, opts.rot_in);
            const rot_out: usize = if (opts.rot_out <= 1) 1 else fmt.largestPow2Divisor(n_out, @min(opts.rot_out, 128));
            const s_name_in = if (rot_in > 1)
                try std.fmt.allocPrint(ta, "L{d}.in.{s}", .{ pl.layer, expert_stem })
            else
                null;
            var sin_words: ?[]u32 = null;
            if (s_name_in) |sn| {
                const sw = try fmt.generateSigns(ta, opts.seed, sn, k_in);
                sin_words = sw;
                const sparts = try ta.alloc(fmt.PartData, 1);
                sparts[0] = .{ .logical = "bits", .st_name = try std.fmt.allocPrint(ta, "{s}.signs", .{sn}), .dtype = "U32", .shape = try ta.dupe(usize, &.{(k_in + 31) / 32}), .bytes = std.mem.sliceAsBytes(sw) };
                try writer.addEntry(.{ .name = sn, .kind = .signs, .layer = pl.layer, .role = "signs", .shape = try ta.dupe(usize, &.{k_in}), .group = "experts", .block = @intCast(rot_in), .n = k_in, .parts = sparts });
            }
            // Stream per-layer H_in / H_out if provided.
            if (hin_reader) |*hr| {
                if (cached_hin_layer != pl.layer) {
                    if (cached_hin) |*ch| ch.deinit();
                    cached_hin = try hr.loadLayer(io, @intCast(pl.layer));
                    cached_hin_layer = pl.layer;
                }
            }
            if (hout_reader) |*hr| {
                if (cached_hout_layer != pl.layer) {
                    if (cached_hout) |*ch| ch.deinit();
                    cached_hout = try hr.loadLayer(io, @intCast(pl.layer));
                    cached_hout_layer = pl.layer;
                }
            }
            const has_specific_hin = cached_hin != null and cached_hin.?.get(expert_stem) != null;
            // Factor shared H_in Cholesky ONCE per (layer, expert_stem/k_in, rot_in) and reuse across all E experts.
            const exp_key = if (has_specific_hin)
                try std.fmt.allocPrint(allocator, "exp:{d}:{s}:{d}:{d}", .{ pl.layer, expert_stem, k_in, rot_in })
            else
                try std.fmt.allocPrint(allocator, "exp:{d}:{d}:{d}", .{ pl.layer, k_in, rot_in });
            var exp_key_owned = true;
            defer if (exp_key_owned) allocator.free(exp_key);
            const exp_entry: *const CachedPreIn = if (pre_in_cache.getPtr(exp_key)) |entry| blk: {
                cholesky_reused += 1;
                break :blk entry;
            } else blk: {
                const h_in = if (has_specific_hin) hblk: {
                    const src = cached_hin.?.get(expert_stem).?;
                    if (src.dim != k_in) return error.DimensionMismatch;
                    const copy = try allocator.dupe(f64, src.data);
                    if (rot_in > 1) hess.rotateHessianInPlace(copy, k_in, rot_in, sin_words.?);
                    break :hblk copy;
                } else try identityHessian(allocator, k_in);
                errdefer allocator.free(h_in);
                var dead_list: std.ArrayList(usize) = .empty;
                errdefer dead_list.deinit(allocator);
                if (has_specific_hin) {
                    for (0..k_in) |j| {
                        if (h_in[j * k_in + j] <= 0.0) try dead_list.append(allocator, j);
                    }
                }
                const dead_cols: []usize = if (dead_list.items.len > 0)
                    try dead_list.toOwnedSlice(allocator)
                else blk2: {
                    dead_list.deinit(allocator);
                    break :blk2 &.{};
                };
                errdefer if (dead_cols.len > 0) allocator.free(dead_cols);
                _ = try hess.prepareHessianIn(h_in, k_in, null, 0, opts.damp);
                var pre = try fq.PrecomputedIn.init(allocator, h_in, k_in);
                errdefer pre.deinit(allocator);
                try pre_in_cache.put(allocator, exp_key, .{ .h_in = h_in, .pre = pre, .dead_cols = dead_cols });
                exp_key_owned = false;
                cholesky_factored += 1;
                break :blk pre_in_cache.getPtr(exp_key).?;
            };
            const pre_ptr: *const fq.PrecomputedIn = &exp_entry.pre;
            const expert_dead_cols: []const usize = exp_entry.dead_cols;
            if (n_exp > 1) cholesky_reused += n_exp - 1;

            const keep: usize = if (opts.keep > 0) opts.keep else if (std.mem.eql(u8, opts.effort, "fast")) code.spec().fast_keep else code.spec().default_keep;
            const is_gu = std.mem.endsWith(u8, expert_stem, "gate_up_proj");
            const batch_e_max: usize = @min(n_exp, @max(@as(usize, 1), (64 * 1024 * 1024) / @max(n_out * k_in * 4, 1)));
            const w_batch = try allocator.alloc(f32, batch_e_max * n_out * k_in);
            defer allocator.free(w_batch);
            const s_batch = try allocator.alloc(f32, batch_e_max * n_out);
            defer allocator.free(s_batch);
            const st_words_per_exp = (k_in / 16) * (n_out / 16) * @as(usize, code.spec().W);
            const streams_batch = try allocator.alloc(u32, batch_e_max * st_words_per_exp);
            defer allocator.free(streams_batch);

            var e0: usize = 0;
            while (e0 < n_exp) {
                const cnt = @min(batch_e_max, n_exp - e0);
                // Unpack + rotate chunk of `cnt` experts into contiguous batch buffer.
                for (0..cnt) |bi| {
                    const wf = try readTensorF32Slice(allocator, sf, tm, (e0 + bi) * n_out * k_in, n_out * k_in);
                    defer allocator.free(wf);
                    const dst = w_batch[bi * n_out * k_in ..][0 .. n_out * k_in];
                    @memcpy(dst, wf);
                    if (metal_ctx != null and rot_in > 1 and rot_in <= 4096) {
                        try metal_ctx.?.fwhtRows(dst, n_out, k_in, rot_in, sin_words, false);
                    } else if (rot_in > 1) {
                        const tmp64 = try allocator.alloc(f64, n_out * k_in);
                        defer allocator.free(tmp64);
                        hess.rotateWeightF64(tmp64, wf, n_out, k_in, rot_in, sin_words, 1, null);
                        for (dst, tmp64) |*d, v| d.* = @floatCast(v);
                    }
                    if (rot_out > 1) {
                        const sk = try std.fmt.allocPrint(ta, "L{d}.out.mlp.experts.{d}.{s}", .{ pl.layer, e0 + bi, if (is_gu) "gate_up" else "down" });
                        const sout_w = try fmt.generateSigns(ta, opts.seed, sk, n_out);
                        if (metal_ctx != null and rot_out <= 128) {
                            try metal_ctx.?.fwhtCols(dst, n_out, k_in, rot_out, sout_w, false);
                        } else {
                            const tmp64 = try allocator.alloc(f64, n_out * k_in);
                            defer allocator.free(tmp64);
                            hess.rotateWeightF64(tmp64, dst, n_out, k_in, 1, null, rot_out, sout_w);
                            for (dst, tmp64) |*d, v| d.* = @floatCast(v);
                        }
                    }
                    if (expert_dead_cols.len > 0) {
                        for (expert_dead_cols) |j| {
                            for (0..n_out) |r| dst[r * k_in + j] = 0.0;
                        }
                    }
                }
                const qcfg_exp: fq.QuantConfig = .{
                    .code = code,
                    .keep = keep,
                    .starts = opts.starts,
                    .damp = opts.damp,
                    .damp_out = opts.damp_out,
                    .rot_in = rot_in,
                    .rot_out = rot_out,
                    .heal = opts.heal,
                    .heal_steps = opts.heal_steps,
                    .energy_preserve = opts.energy_preserve,
                    .metal = metal_ctx,
                };
                var chunk_has_hout = cached_hout != null and cached_hout.?.get(expert_stem) != null;
                if (!chunk_has_hout and cached_hout != null) {
                    for (0..cnt) |bi| {
                        const ei = e0 + bi;
                        const ek1 = try std.fmt.allocPrint(ta, "mlp.experts.{d}.{s}", .{ ei, if (is_gu) "gate_up" else "down" });
                        const ek2 = try std.fmt.allocPrint(ta, "mlp.experts.{d}.{s}", .{ ei, if (is_gu) "gate_up_proj" else "down_proj" });
                        if (cached_hout.?.get(ek1) != null or cached_hout.?.get(ek2) != null) {
                            chunk_has_hout = true;
                            break;
                        }
                    }
                }
                if (chunk_has_hout) {
                    const ch = &cached_hout.?;
                    for (0..cnt) |bi| {
                        const ei = e0 + bi;
                        const dst = w_batch[bi * n_out * k_in ..][0 .. n_out * k_in];
                        const ek1 = try std.fmt.allocPrint(ta, "mlp.experts.{d}.{s}", .{ ei, if (is_gu) "gate_up" else "down" });
                        const ek2 = try std.fmt.allocPrint(ta, "mlp.experts.{d}.{s}", .{ ei, if (is_gu) "gate_up_proj" else "down_proj" });
                        const h_opt = ch.get(ek1) orelse ch.get(ek2) orelse ch.get(expert_stem);
                        var pr = if (h_opt) |hsrc| hblk: {
                            if (hsrc.dim != n_out) return error.DimensionMismatch;
                            const ho = try allocator.dupe(f64, hsrc.data);
                            defer allocator.free(ho);
                            if (rot_out > 1) {
                                const sk = try std.fmt.allocPrint(ta, "L{d}.out.mlp.experts.{d}.{s}", .{ pl.layer, ei, if (is_gu) "gate_up" else "down" });
                                const sout_w = try fmt.generateSigns(ta, opts.seed, sk, n_out);
                                hess.rotateHessianInPlace(ho, n_out, rot_out, sout_w);
                            }
                            _ = try hess.prepareHout(ho, n_out, opts.damp_out);
                            break :hblk try fq.quantizePackedTwoSidedWithPre(allocator, &ws, pre_ptr, dst, ho, n_out, k_in, qcfg_exp);
                        } else try fq.quantizePackedOneSidedWithPre(allocator, &ws, pre_ptr, dst, n_out, k_in, qcfg_exp);
                        defer pr.deinit(allocator);
                        @memcpy(streams_batch[bi * st_words_per_exp ..][0..st_words_per_exp], pr.streams);
                        @memcpy(s_batch[bi * n_out ..][0..n_out], pr.s_row);
                    }
                } else {
                    // ONE mega Metal 4 dispatch per column slab across all `cnt * (n_out/16)` tiles!
                    try fq.quantizePackedOneSidedBatch(
                        allocator,
                        &ws,
                        pre_ptr,
                        w_batch[0 .. cnt * n_out * k_in],
                        cnt,
                        n_out,
                        k_in,
                        qcfg_exp,
                        streams_batch[0 .. cnt * st_words_per_exp],
                        s_batch[0 .. cnt * n_out],
                        null,
                    );
                }
                for (0..cnt) |bi| {
                    const ei = e0 + bi;
                    const ename = try std.fmt.allocPrint(ta, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ minfo.prefix, pl.layer, ei, if (is_gu) "gate_up" else "down" });
                    const n_parts: usize = if (rot_out > 1) 3 else 2;
                    const parts = try ta.alloc(fmt.PartData, n_parts);
                    var pi: usize = 0;
                    if (rot_out > 1) {
                        const sk = try std.fmt.allocPrint(ta, "L{d}.out.mlp.experts.{d}.{s}", .{ pl.layer, ei, if (is_gu) "gate_up" else "down" });
                        const sout_w = try fmt.generateSigns(ta, opts.seed, sk, n_out);
                        parts[pi] = .{ .logical = "out_signs", .st_name = try std.fmt.allocPrint(ta, "{s}.out_signs", .{ename}), .dtype = "U32", .shape = try ta.dupe(usize, &.{(n_out + 31) / 32}), .bytes = std.mem.sliceAsBytes(sout_w) };
                        pi += 1;
                    }
                    parts[pi] = .{ .logical = "s_row", .st_name = try std.fmt.allocPrint(ta, "{s}.s_row", .{ename}), .dtype = "F32", .shape = try ta.dupe(usize, &.{n_out}), .bytes = std.mem.sliceAsBytes(s_batch[bi * n_out ..][0..n_out]), .force_align_256 = true };
                    pi += 1;
                    parts[pi] = .{ .logical = "streams", .st_name = try std.fmt.allocPrint(ta, "{s}.streams", .{ename}), .dtype = "U32", .shape = try ta.dupe(usize, &.{ k_in / 16, n_out / 16, code.spec().W }), .bytes = std.mem.sliceAsBytes(streams_batch[bi * st_words_per_exp ..][0..st_words_per_exp]), .force_align_256 = true };
                    try writer.addEntry(.{
                        .name = ename,
                        .kind = .@"packed",
                        .layer = pl.layer,
                        .role = "experts",
                        .shape = try ta.dupe(usize, &.{ n_out, k_in }),
                        .group = "experts",
                        .code = code,
                        .effort = opts.effort,
                        .unit_bits = code.spec().unit_bits,
                        .rot_in = @intCast(rot_in),
                        .rot_out = @intCast(rot_out),
                        .sign_in = s_name_in,
                        .parts = parts,
                    });
                }
                e0 += cnt;
            }
            continue;
        }

        // 4) 2D Packed decoder linear projection
        if (pl_opt != null and tm.ndim == 2 and isPackedLinearLocal(pl_opt.?.local) and
            tm.shape[0] % 16 == 0 and tm.shape[1] % 16 == 0)
        {
            const pl = pl_opt.?;
            const n_out = tm.shape[0];
            const k_in = tm.shape[1];
            const role = roleForLocal(pl.local);
            const code = budget_codes.get(tm.name) orelse
                (if (std.mem.eql(u8, role, "attn") or std.mem.eql(u8, role, "linear_attn"))
                    (opts.attn_code orelse opts.code)
                else
                    opts.code);
            const rot_in: usize = if (opts.rot_in == 0) fmt.largestPow2Divisor(k_in, 16384) else fmt.largestPow2Divisor(k_in, opts.rot_in);
            const rot_out: usize = if (opts.rot_out <= 1) 1 else fmt.largestPow2Divisor(n_out, @min(opts.rot_out, 128));
            const stem = localStemNoWeight(pl.local);
            const s_name_in = if (rot_in > 1)
                try std.fmt.allocPrint(ta, "L{d}.in.{s}", .{ pl.layer, stem })
            else
                null;
            var sin_words: ?[]u32 = null;
            if (s_name_in) |sn| {
                const sw = try fmt.generateSigns(ta, opts.seed, sn, k_in);
                sin_words = sw;
                const sparts = try ta.alloc(fmt.PartData, 1);
                sparts[0] = .{ .logical = "bits", .st_name = try std.fmt.allocPrint(ta, "{s}.signs", .{sn}), .dtype = "U32", .shape = try ta.dupe(usize, &.{(k_in + 31) / 32}), .bytes = std.mem.sliceAsBytes(sw) };
                try writer.addEntry(.{ .name = sn, .kind = .signs, .layer = pl.layer, .role = "signs", .shape = try ta.dupe(usize, &.{k_in}), .group = "core", .block = @intCast(rot_in), .n = k_in, .parts = sparts });
            }
            var sout_words: ?[]u32 = null;
            if (rot_out > 1) {
                const sk = try std.fmt.allocPrint(ta, "L{d}.out.{s}", .{ pl.layer, stem });
                sout_words = try fmt.generateSigns(ta, opts.seed, sk, n_out);
            }

            // Stream per-layer H_out / H_in if provided.
            if (hout_reader) |*hr| {
                if (cached_hout_layer != pl.layer) {
                    if (cached_hout) |*ch| ch.deinit();
                    cached_hout = try hr.loadLayer(io, @intCast(pl.layer));
                    cached_hout_layer = pl.layer;
                }
            }
            if (hin_reader) |*hr| {
                if (cached_hin_layer != pl.layer) {
                    if (cached_hin) |*ch| ch.deinit();
                    cached_hin = try hr.loadLayer(io, @intCast(pl.layer));
                    cached_hin_layer = pl.layer;
                }
            }

            const wf = try readTensorF32Slice(allocator, sf, tm, 0, n_out * k_in);
            defer allocator.free(wf);
            const w_rot = try allocator.dupe(f32, wf);
            defer allocator.free(w_rot);
            if (metal_ctx != null and rot_in > 1 and rot_in <= 4096) {
                try metal_ctx.?.fwhtRows(w_rot, n_out, k_in, rot_in, sin_words, false);
                if (rot_out > 1 and rot_out <= 128) try metal_ctx.?.fwhtCols(w_rot, n_out, k_in, rot_out, sout_words, false);
            } else if (rot_in > 1 or rot_out > 1) {
                const tmp64 = try allocator.alloc(f64, n_out * k_in);
                defer allocator.free(tmp64);
                hess.rotateWeightF64(tmp64, wf, n_out, k_in, rot_in, sin_words, rot_out, sout_words);
                for (w_rot, tmp64) |*d, v| d.* = @floatCast(v);
            }

            const has_specific_hin = cached_hin != null and cached_hin.?.get(stem) != null;
            const dkey = if (has_specific_hin)
                try std.fmt.allocPrint(allocator, "lin:{d}:{s}:{d}:{d}", .{ pl.layer, stem, k_in, rot_in })
            else
                try std.fmt.allocPrint(allocator, "id:{d}:{d}", .{ k_in, rot_in });
            var dkey_owned = true;
            defer if (dkey_owned) allocator.free(dkey);
            const pre_in_ptr: *const fq.PrecomputedIn = if (pre_in_cache.getPtr(dkey)) |entry| blk: {
                cholesky_reused += 1;
                break :blk &entry.pre;
            } else blk: {
                const h_in = if (has_specific_hin) hblk: {
                    const src = cached_hin.?.get(stem).?;
                    if (src.dim != k_in) return error.DimensionMismatch;
                    const copy = try allocator.dupe(f64, src.data);
                    if (rot_in > 1) hess.rotateHessianInPlace(copy, k_in, rot_in, sin_words.?);
                    break :hblk copy;
                } else try identityHessian(allocator, k_in);
                errdefer allocator.free(h_in);
                _ = try hess.prepareHessianIn(h_in, k_in, if (has_specific_hin) w_rot else null, n_out, opts.damp);
                var pre = try fq.PrecomputedIn.init(allocator, h_in, k_in);
                errdefer pre.deinit(allocator);
                try pre_in_cache.put(allocator, dkey, .{ .h_in = h_in, .pre = pre });
                dkey_owned = false;
                cholesky_factored += 1;
                break :blk &pre_in_cache.getPtr(dkey).?.pre;
            };

            const keep: usize = if (opts.keep > 0) opts.keep else if (std.mem.eql(u8, opts.effort, "fast")) code.spec().fast_keep else code.spec().default_keep;
            const qcfg: fq.QuantConfig = .{
                .code = code,
                .keep = keep,
                .starts = opts.starts,
                .damp = opts.damp,
                .damp_out = opts.damp_out,
                .rot_in = rot_in,
                .rot_out = rot_out,
                .heal = opts.heal,
                .heal_steps = opts.heal_steps,
                .energy_preserve = opts.energy_preserve,
                .metal = metal_ctx,
            };

            var pr = if (cached_hout != null and cached_hout.?.get(stem) != null) blk: {
                const hsrc = cached_hout.?.get(stem).?;
                if (hsrc.dim != n_out) return error.DimensionMismatch;
                const ho = try allocator.dupe(f64, hsrc.data);
                defer allocator.free(ho);
                if (rot_out > 1) hess.rotateHessianInPlace(ho, n_out, rot_out, sout_words.?);
                _ = try hess.prepareHout(ho, n_out, opts.damp_out);
                break :blk try fq.quantizePackedTwoSidedWithPre(allocator, &ws, pre_in_ptr, w_rot, ho, n_out, k_in, qcfg);
            } else try fq.quantizePackedOneSidedWithPre(allocator, &ws, pre_in_ptr, w_rot, n_out, k_in, qcfg);
            defer pr.deinit(allocator);

            const n_parts: usize = if (rot_out > 1) 3 else 2;
            const parts = try ta.alloc(fmt.PartData, n_parts);
            var pi: usize = 0;
            if (rot_out > 1) {
                parts[pi] = .{ .logical = "out_signs", .st_name = try std.fmt.allocPrint(ta, "{s}.out_signs", .{tm.name}), .dtype = "U32", .shape = try ta.dupe(usize, &.{(n_out + 31) / 32}), .bytes = std.mem.sliceAsBytes(sout_words.?) };
                pi += 1;
            }
            parts[pi] = .{ .logical = "s_row", .st_name = try std.fmt.allocPrint(ta, "{s}.s_row", .{tm.name}), .dtype = "F32", .shape = try ta.dupe(usize, &.{n_out}), .bytes = std.mem.sliceAsBytes(pr.s_row), .force_align_256 = true };
            pi += 1;
            parts[pi] = .{ .logical = "streams", .st_name = try std.fmt.allocPrint(ta, "{s}.streams", .{tm.name}), .dtype = "U32", .shape = try ta.dupe(usize, &.{ k_in / 16, n_out / 16, code.spec().W }), .bytes = std.mem.sliceAsBytes(pr.streams), .force_align_256 = true };
            try writer.addEntry(.{
                .name = tm.name,
                .kind = .@"packed",
                .layer = pl.layer,
                .role = role,
                .shape = tm.shapeSlice(),
                .group = "core",
                .code = code,
                .effort = opts.effort,
                .unit_bits = pr.unit_bits,
                .rot_in = @intCast(rot_in),
                .rot_out = @intCast(rot_out),
                .sign_in = s_name_in,
                .parts = parts,
            });
            continue;
        }

        // 5) Everything else (norms, routers, conv1d, A_log, dt_bias, vision, tables) -> exact verbatim
        const grp: []const u8 = if (std.mem.indexOf(u8, tm.name, ".visual.") != null)
            "vision"
        else if (std.mem.indexOf(u8, tm.name, "ple_embedding") != null)
            "tables"
        else
            "native";
        const role: []const u8 = if (pl_opt) |pl| roleForLocal(pl.local) else "exact_misc";
        const parts = try ta.alloc(fmt.PartData, 1);
        parts[0] = .{
            .logical = "data",
            .st_name = tm.name,
            .dtype = tm.dtype.name(),
            .shape = tm.shapeSlice(),
            .bytes = sf.data(tm),
        };
        try writer.addEntry(.{
            .name = tm.name,
            .kind = .exact,
            .layer = layer_idx,
            .role = role,
            .shape = tm.shapeSlice(),
            .group = grp,
            .dtype = tm.dtype.name(),
            .parts = parts,
        });
    }

    const receipt = try writer.finish();

    const cfg_out = try fmt.injectQuantizationConfig(allocator, minfo.config_raw, opts.snapshot);
    defer allocator.free(cfg_out);
    const cfg_dst = try std.fs.path.join(allocator, &.{ opts.output_dir, "config.json" });
    defer allocator.free(cfg_dst);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_dst, .data = cfg_out });
    try copyOptionalMetaFiles(allocator, io, opts.input_dir, opts.output_dir);

    const t_end = std.Io.Clock.Timestamp.now(io, .awake);
    const elapsed_s = @as(f64, @floatFromInt(t_start.durationTo(t_end).raw.toNanoseconds())) / 1e9;
    const n_layers: usize = if (saw_any_layer) @intCast(max_layer_seen + 1) else 1;
    std.debug.print(
        "[fitq2-convert] OK: {d} shards, {d} B payload, {d} B total | {d:.3} s ({d:.3} s/layer across {d}L) | chol_factored={d} chol_reused={d} | weights_sha256={s}\n",
        .{
            receipt.n_shards,
            receipt.total_payload_bytes,
            receipt.total_shard_bytes,
            elapsed_s,
            elapsed_s / @as(f64, @floatFromInt(n_layers)),
            n_layers,
            cholesky_factored,
            cholesky_reused,
            &receipt.weights_sha256,
        },
    );
    return receipt;
}

pub fn runCli(allocator: Allocator, io: Io, args: []const []const u8) !void {
    const opts = try parseArgs(args);
    _ = try convert(allocator, io, opts);
}

test "fitq2-convert end-to-end synthetic BF16 dense model with H2HT H_out + --heal" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const rlen = try tmp.dir.realPath(io, &pbuf);
    const root = pbuf[0..rlen];

    const in_dir = try std.fs.path.join(alloc, &.{ root, "in_model" });
    defer alloc.free(in_dir);
    const hout_dir = try std.fs.path.join(alloc, &.{ root, "hout" });
    defer alloc.free(hout_dir);
    const out_dir = try std.fs.path.join(alloc, &.{ root, "out_fitq2" });
    defer alloc.free(out_dir);
    try Io.Dir.cwd().createDirPath(io, in_dir);
    try Io.Dir.cwd().createDirPath(io, hout_dir);

    const cfg_json =
        \\{"model_type":"qwen3_5","num_hidden_layers":1,"hidden_size":128,"vocab_size":32}
    ;
    const cfg_path = try std.fs.path.join(alloc, &.{ in_dir, "config.json" });
    defer alloc.free(cfg_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_path, .data = cfg_json });

    const sw = @import("safetensors_write");
    var prng = std.Random.DefaultPrng.init(0x2026_1226);
    const rng = prng.random();
    const n: usize = 64;
    const k: usize = 128;
    const q_bf16 = try alloc.alloc(u16, n * k);
    defer alloc.free(q_bf16);
    for (q_bf16) |*v| {
        const f: f32 = (rng.float(f32) * 2.0 - 1.0) * 0.25;
        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
    const emb_f32 = try alloc.alloc(f32, 32 * k);
    defer alloc.free(emb_f32);
    for (emb_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.2;
    const head_f32 = try alloc.alloc(f32, 32 * k);
    defer alloc.free(head_f32);
    for (head_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.2;
    const norm_f32: [k]f32 = @splat(1.0);

    const in_st = try std.fs.path.join(alloc, &.{ in_dir, "model.safetensors" });
    defer alloc.free(in_st);
    const q_sh = [_]usize{ n, k };
    const e_sh = [_]usize{ 32, k };
    const n_sh = [_]usize{k};
    try sw.write(alloc, io, in_st, &.{
        .{ .name = "model.language_model.embed_tokens.weight", .dtype = "F32", .shape = &e_sh, .data = std.mem.sliceAsBytes(emb_f32) },
        .{ .name = "lm_head.weight", .dtype = "F32", .shape = &e_sh, .data = std.mem.sliceAsBytes(head_f32) },
        .{ .name = "model.language_model.layers.0.self_attn.q_proj.weight", .dtype = "BF16", .shape = &q_sh, .data = std.mem.sliceAsBytes(q_bf16) },
        .{ .name = "model.language_model.layers.0.input_layernorm.weight", .dtype = "F32", .shape = &n_sh, .data = std.mem.sliceAsBytes(&norm_f32) },
    });

    // Write H2HT H_out for self_attn.q_proj (64x64 identity + small correlation).
    const hname = "self_attn.q_proj";
    const triu_len = (n * (n + 1)) / 2;
    const triu = try alloc.alloc(f32, triu_len);
    defer alloc.free(triu);
    var ti: usize = 0;
    for (0..n) |i| {
        for (i..n) |j| {
            triu[ti] = if (i == j) (1.0 + 0.05 * @as(f32, @floatFromInt(i))) else (if (j == i + 1) 0.1 else 0.0);
            ti += 1;
        }
    }
    var haw: std.Io.Writer.Allocating = .init(alloc);
    defer haw.deinit();
    try haw.writer.writeAll("H2HT");
    try haw.writer.writeInt(u32, 1, .little);
    try haw.writer.writeInt(u32, 1, .little);
    try haw.writer.writeInt(u32, hname.len, .little);
    try haw.writer.writeInt(u32, n, .little);
    try haw.writer.writeInt(u32, 1, .little);
    try haw.writer.writeAll(hname);
    try haw.writer.writeAll(std.mem.sliceAsBytes(triu));
    const hbin_path = try std.fs.path.join(alloc, &.{ hout_dir, "layer000.bin" });
    defer alloc.free(hbin_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = hbin_path, .data = haw.written() });
    const hman_path = try std.fs.path.join(alloc, &.{ hout_dir, "manifest.json" });
    defer alloc.free(hman_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = hman_path, .data = "{\"files\":{\"layer000.bin\":\"\"}}" });

    const receipt = try convert(alloc, io, .{
        .input_dir = in_dir,
        .output_dir = out_dir,
        .code = .fq4,
        .keep = 64,
        .hout_dir = hout_dir,
        .rot_in = 128,
        .rot_out = 1,
        .heal = true,
        .heal_steps = 2,
        .shard_bytes = 0,
        .use_metal = true,
    });
    try std.testing.expectEqual(@as(usize, 1), receipt.n_shards);
    try std.testing.expectEqual(@as(u64, 0), receipt.total_shard_bytes % fmt.align_shard);
}

test "isFusedMoeExpertLocal and convert match .weight-suffixed fused MoE tensors" {
    try std.testing.expect(isFusedMoeExpertLocal("mlp.experts.gate_up_proj"));
    try std.testing.expect(isFusedMoeExpertLocal("mlp.experts.down_proj"));
    try std.testing.expect(isFusedMoeExpertLocal("mlp.experts.gate_up_proj.weight"));
    try std.testing.expect(isFusedMoeExpertLocal("mlp.experts.down_proj.weight"));
    try std.testing.expect(!isFusedMoeExpertLocal("mlp.experts.gate_up_proj.bias"));
    try std.testing.expect(!isFusedMoeExpertLocal("mlp.gate.weight"));

    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const rlen = try tmp.dir.realPath(io, &pbuf);
    const root = pbuf[0..rlen];

    const in_dir = try std.fs.path.join(alloc, &.{ root, "in_moe" });
    defer alloc.free(in_dir);
    const out_dir = try std.fs.path.join(alloc, &.{ root, "out_moe" });
    defer alloc.free(out_dir);
    try Io.Dir.cwd().createDirPath(io, in_dir);

    const cfg_json =
        \\{"model_type":"qwen4_exp","num_hidden_layers":1,"hidden_size":64,"vocab_size":16}
    ;
    const cfg_path = try std.fs.path.join(alloc, &.{ in_dir, "config.json" });
    defer alloc.free(cfg_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_path, .data = cfg_json });

    const sw = @import("safetensors_write");
    var prng = std.Random.DefaultPrng.init(0x2026_1227);
    const rng = prng.random();
    const e_cnt: usize = 2;
    const n_gu: usize = 32;
    const k_in: usize = 64;
    const n_dn: usize = 64;
    const k_dn: usize = 16;

    const gu_f32 = try alloc.alloc(f32, e_cnt * n_gu * k_in);
    defer alloc.free(gu_f32);
    for (gu_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.25;
    const dn_f32 = try alloc.alloc(f32, e_cnt * n_dn * k_dn);
    defer alloc.free(dn_f32);
    for (dn_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.25;

    const in_st = try std.fs.path.join(alloc, &.{ in_dir, "model.safetensors" });
    defer alloc.free(in_st);
    const gu_sh = [_]usize{ e_cnt, n_gu, k_in };
    const dn_sh = [_]usize{ e_cnt, n_dn, k_dn };
    try sw.write(alloc, io, in_st, &.{
        .{ .name = "model.language_model.layers.0.mlp.experts.gate_up_proj.weight", .dtype = "F32", .shape = &gu_sh, .data = std.mem.sliceAsBytes(gu_f32) },
        .{ .name = "model.language_model.layers.0.mlp.experts.down_proj.weight", .dtype = "F32", .shape = &dn_sh, .data = std.mem.sliceAsBytes(dn_f32) },
    });

    _ = try convert(alloc, io, .{
        .input_dir = in_dir,
        .output_dir = out_dir,
        .code = .fq4,
        .expert_code = .fq2,
        .keep = 4,
        .rot_in = 16,
        .rot_out = 1,
        .shard_bytes = 0,
        .use_metal = false,
    });

    const man_path = try std.fs.path.join(alloc, &.{ out_dir, "fitq_manifest.json" });
    defer alloc.free(man_path);
    const man = try Io.Dir.cwd().readFileAlloc(io, man_path, alloc, .limited(1024 * 1024));
    defer alloc.free(man);

    // Must pack BOTH gate_up_proj.weight and down_proj.weight with expert_code=fq2,
    // without leaving raw .weight tensors as exact copies or misnaming gate_up as down.
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, man, .{});
    defer parsed.deinit();
    const tensors = parsed.value.object.get("tensors").?.object;
    const expected = [_]struct { name: []const u8, sign_in: []const u8 }{
        .{ .name = "model.language_model.layers.0.mlp.experts.0.gate_up", .sign_in = "L0.in.mlp.experts.gate_up_proj" },
        .{ .name = "model.language_model.layers.0.mlp.experts.1.gate_up", .sign_in = "L0.in.mlp.experts.gate_up_proj" },
        .{ .name = "model.language_model.layers.0.mlp.experts.0.down", .sign_in = "L0.in.mlp.experts.down_proj" },
        .{ .name = "model.language_model.layers.0.mlp.experts.1.down", .sign_in = "L0.in.mlp.experts.down_proj" },
    };
    for (expected) |exp| {
        const entry = tensors.get(exp.name).?.object;
        try std.testing.expectEqualStrings("packed", entry.get("kind").?.string);
        try std.testing.expectEqualStrings("fq2", entry.get("code").?.string);
        try std.testing.expectEqualStrings(exp.sign_in, entry.get("sign_in").?.string);
    }
    try std.testing.expect(tensors.get("model.language_model.layers.0.mlp.experts.gate_up_proj.weight") == null);
    try std.testing.expect(tensors.get("model.language_model.layers.0.mlp.experts.down_proj.weight") == null);
}

test "fitq2-convert honors --hin on fused MoE experts and copies tokenizer assets" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const rlen = try tmp.dir.realPath(io, &pbuf);
    const root = pbuf[0..rlen];

    const in_dir = try std.fs.path.join(alloc, &.{ root, "in_moe_hin" });
    defer alloc.free(in_dir);
    const hin_dir = try std.fs.path.join(alloc, &.{ root, "hin" });
    defer alloc.free(hin_dir);
    const out_id = try std.fs.path.join(alloc, &.{ root, "out_id" });
    defer alloc.free(out_id);
    const out_hin = try std.fs.path.join(alloc, &.{ root, "out_hin" });
    defer alloc.free(out_hin);
    try Io.Dir.cwd().createDirPath(io, in_dir);
    try Io.Dir.cwd().createDirPath(io, hin_dir);

    const cfg_path = try std.fs.path.join(alloc, &.{ in_dir, "config.json" });
    defer alloc.free(cfg_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_path, .data = "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":1,\"hidden_size\":32,\"vocab_size\":16}" });

    // Populate SentencePiece + auxiliary tokenizer assets (no tokenizer.json).
    const tok_assets = [_]struct { name: []const u8, data: []const u8 }{
        .{ .name = "tokenizer.model", .data = "SPM_FAKE_MODEL_BYTES" },
        .{ .name = "special_tokens_map.json", .data = "{\"eos_token\":\"</s>\"}" },
        .{ .name = "added_tokens.json", .data = "{\"<extra>\":15}" },
        .{ .name = "vocab.json", .data = "{\"a\":0}" },
        .{ .name = "merges.txt", .data = "#version: 0.2\n" },
        .{ .name = "tokenizer_config.json", .data = "{\"tokenizer_class\":\"LlamaTokenizer\"}" },
    };
    for (tok_assets) |ta| {
        const p = try std.fs.path.join(alloc, &.{ in_dir, ta.name });
        defer alloc.free(p);
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = ta.data });
    }

    const sw = @import("safetensors_write");
    var prng = std.Random.DefaultPrng.init(0x2026_1228);
    const rng = prng.random();
    const e_cnt: usize = 2;
    const n_gu: usize = 16;
    const k_in: usize = 32;
    const gu_f32 = try alloc.alloc(f32, e_cnt * n_gu * k_in);
    defer alloc.free(gu_f32);
    for (gu_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.4;
    const in_st = try std.fs.path.join(alloc, &.{ in_dir, "model.safetensors" });
    defer alloc.free(in_st);
    const gu_sh = [_]usize{ e_cnt, n_gu, k_in };
    try sw.write(alloc, io, in_st, &.{
        .{ .name = "model.language_model.layers.0.mlp.experts.gate_up_proj.weight", .dtype = "F32", .shape = &gu_sh, .data = std.mem.sliceAsBytes(gu_f32) },
    });

    // Write strongly anisotropic H2HT H_in for mlp.experts.gate_up_proj (32x32).
    const hname = "mlp.experts.gate_up_proj";
    const triu_len = (k_in * (k_in + 1)) / 2;
    const triu = try alloc.alloc(f32, triu_len);
    defer alloc.free(triu);
    var ti: usize = 0;
    for (0..k_in) |i| {
        for (i..k_in) |j| {
            triu[ti] = if (i == j)
                (if (i < 8) 100.0 else 0.05)
            else if (j == i + 1 and j < 8)
                25.0
            else if (j == i + 1)
                0.0
            else
                0.0;
            ti += 1;
        }
    }
    var haw: std.Io.Writer.Allocating = .init(alloc);
    defer haw.deinit();
    try haw.writer.writeAll("H2HT");
    try haw.writer.writeInt(u32, 1, .little);
    try haw.writer.writeInt(u32, 1, .little);
    try haw.writer.writeInt(u32, hname.len, .little);
    try haw.writer.writeInt(u32, k_in, .little);
    try haw.writer.writeInt(u32, 1, .little);
    try haw.writer.writeAll(hname);
    try haw.writer.writeAll(std.mem.sliceAsBytes(triu));
    const hbin_path = try std.fs.path.join(alloc, &.{ hin_dir, "layer000.bin" });
    defer alloc.free(hbin_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = hbin_path, .data = haw.written() });
    const hman_path = try std.fs.path.join(alloc, &.{ hin_dir, "manifest.json" });
    defer alloc.free(hman_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = hman_path, .data = "{\"files\":{\"layer000.bin\":\"\"}}" });

    const r_id = try convert(alloc, io, .{
        .input_dir = in_dir,
        .output_dir = out_id,
        .code = .fq4,
        .expert_code = .fq2,
        .keep = 4,
        .rot_in = 16,
        .rot_out = 1,
        .shard_bytes = 0,
        .use_metal = false,
    });
    const r_hin = try convert(alloc, io, .{
        .input_dir = in_dir,
        .output_dir = out_hin,
        .code = .fq4,
        .expert_code = .fq2,
        .keep = 4,
        .hin_dir = hin_dir,
        .rot_in = 16,
        .rot_out = 1,
        .shard_bytes = 0,
        .use_metal = false,
    });

    // Supplied anisotropic H_in must actually change expert quantization vs identity H_in.
    try std.testing.expect(!std.mem.eql(u8, &r_id.weights_sha256, &r_hin.weights_sha256));

    // All present tokenizer assets must be copied verbatim to the output directory.
    for (tok_assets) |ta| {
        const dst = try std.fs.path.join(alloc, &.{ out_hin, ta.name });
        defer alloc.free(dst);
        const got = try Io.Dir.cwd().readFileAlloc(io, dst, alloc, .limited(4096));
        defer alloc.free(got);
        try std.testing.expectEqualStrings(ta.data, got);
    }
}

test "fitq2-convert includes fused experts in --budget-bpw and masks dead H_in columns" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const rlen = try tmp.dir.realPath(io, &pbuf);
    const root = pbuf[0..rlen];

    const in_dir = try std.fs.path.join(alloc, &.{ root, "in_budget_dead" });
    defer alloc.free(in_dir);
    const hin_dead = try std.fs.path.join(alloc, &.{ root, "hin_dead" });
    defer alloc.free(hin_dead);
    const out_budget = try std.fs.path.join(alloc, &.{ root, "out_budget" });
    defer alloc.free(out_budget);
    const out_dead = try std.fs.path.join(alloc, &.{ root, "out_dead" });
    defer alloc.free(out_dead);
    const out_dead_zeroed = try std.fs.path.join(alloc, &.{ root, "out_dead_zeroed" });
    defer alloc.free(out_dead_zeroed);
    try Io.Dir.cwd().createDirPath(io, in_dir);
    try Io.Dir.cwd().createDirPath(io, hin_dead);

    const cfg_path = try std.fs.path.join(alloc, &.{ in_dir, "config.json" });
    defer alloc.free(cfg_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_path, .data = "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":1,\"hidden_size\":16,\"vocab_size\":16}" });

    const sw = @import("safetensors_write");
    var prng = std.Random.DefaultPrng.init(0x2026_1229);
    const rng = prng.random();
    const e_cnt: usize = 2;
    const n_gu: usize = 16;
    const k_in: usize = 16;
    const gu_f32 = try alloc.alloc(f32, e_cnt * n_gu * k_in);
    defer alloc.free(gu_f32);
    for (gu_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;
    const q_f32 = try alloc.alloc(f32, n_gu * k_in);
    defer alloc.free(q_f32);
    for (q_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;

    const in_st = try std.fs.path.join(alloc, &.{ in_dir, "model.safetensors" });
    defer alloc.free(in_st);
    const gu_sh = [_]usize{ e_cnt, n_gu, k_in };
    const q_sh = [_]usize{ n_gu, k_in };
    try sw.write(alloc, io, in_st, &.{
        .{ .name = "model.language_model.layers.0.mlp.experts.gate_up_proj.weight", .dtype = "F32", .shape = &gu_sh, .data = std.mem.sliceAsBytes(gu_f32) },
        .{ .name = "model.language_model.layers.0.self_attn.q_proj.weight", .dtype = "F32", .shape = &q_sh, .data = std.mem.sliceAsBytes(q_f32) },
    });

    // 1) --budget-bpw with tight target must override default expert_code=fq5 down below fq5.
    _ = try convert(alloc, io, .{
        .input_dir = in_dir,
        .output_dir = out_budget,
        .code = .fq5,
        .expert_code = .fq5,
        .budget_bpw = 2.0,
        .keep = 4,
        .rot_in = 1,
        .rot_out = 1,
        .shard_bytes = 0,
        .use_metal = false,
    });
    const man_path = try std.fs.path.join(alloc, &.{ out_budget, "fitq_manifest.json" });
    defer alloc.free(man_path);
    const man = try Io.Dir.cwd().readFileAlloc(io, man_path, alloc, .limited(1024 * 1024));
    defer alloc.free(man);
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, man, .{});
    defer parsed.deinit();
    const exp0 = parsed.value.object.get("tensors").?.object.get("model.language_model.layers.0.mlp.experts.0.gate_up").?.object;
    const exp_code_str = exp0.get("code").?.string;
    try std.testing.expect(!std.mem.eql(u8, exp_code_str, "fq5"));

    // 2) Dead-channel H_in (col 0 = 0.0) must match quantizing weights with col 0 pre-zeroed.
    const hname = "mlp.experts.gate_up_proj";
    const triu_len = (k_in * (k_in + 1)) / 2;
    const triu = try alloc.alloc(f32, triu_len);
    defer alloc.free(triu);
    var ti: usize = 0;
    for (0..k_in) |i| {
        for (i..k_in) |j| {
            triu[ti] = if (i == j) (if (i == 0) 0.0 else 1.0) else 0.0;
            ti += 1;
        }
    }
    var haw: std.Io.Writer.Allocating = .init(alloc);
    defer haw.deinit();
    try haw.writer.writeAll("H2HT");
    try haw.writer.writeInt(u32, 1, .little);
    try haw.writer.writeInt(u32, 1, .little);
    try haw.writer.writeInt(u32, hname.len, .little);
    try haw.writer.writeInt(u32, k_in, .little);
    try haw.writer.writeInt(u32, 1, .little);
    try haw.writer.writeAll(hname);
    try haw.writer.writeAll(std.mem.sliceAsBytes(triu));
    const hbin_path = try std.fs.path.join(alloc, &.{ hin_dead, "layer000.bin" });
    defer alloc.free(hbin_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = hbin_path, .data = haw.written() });
    const hman_path = try std.fs.path.join(alloc, &.{ hin_dead, "manifest.json" });
    defer alloc.free(hman_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = hman_path, .data = "{\"files\":{\"layer000.bin\":\"\"}}" });

    const r_dead = try convert(alloc, io, .{
        .input_dir = in_dir,
        .output_dir = out_dead,
        .code = .fq2,
        .keep = 4,
        .hin_dir = hin_dead,
        .rot_in = 1,
        .rot_out = 1,
        .shard_bytes = 0,
        .use_metal = false,
    });
    // Rewrite input with col 0 explicitly zeroed and confirm bit-identical weights_sha256.
    const in_zero = try std.fs.path.join(alloc, &.{ root, "in_zero" });
    defer alloc.free(in_zero);
    try Io.Dir.cwd().createDirPath(io, in_zero);
    const cfg_zero = try std.fs.path.join(alloc, &.{ in_zero, "config.json" });
    defer alloc.free(cfg_zero);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_zero, .data = "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":1,\"hidden_size\":16,\"vocab_size\":16}" });
    for (0..e_cnt) |ei| {
        for (0..n_gu) |r| gu_f32[(ei * n_gu + r) * k_in + 0] = 0.0;
    }
    const in_zero_st = try std.fs.path.join(alloc, &.{ in_zero, "model.safetensors" });
    defer alloc.free(in_zero_st);
    try sw.write(alloc, io, in_zero_st, &.{
        .{ .name = "model.language_model.layers.0.mlp.experts.gate_up_proj.weight", .dtype = "F32", .shape = &gu_sh, .data = std.mem.sliceAsBytes(gu_f32) },
        .{ .name = "model.language_model.layers.0.self_attn.q_proj.weight", .dtype = "F32", .shape = &q_sh, .data = std.mem.sliceAsBytes(q_f32) },
    });
    const r_zeroed = try convert(alloc, io, .{
        .input_dir = in_zero,
        .output_dir = out_dead_zeroed,
        .code = .fq2,
        .keep = 4,
        .hin_dir = hin_dead,
        .rot_in = 1,
        .rot_out = 1,
        .shard_bytes = 0,
        .use_metal = false,
    });
    try std.testing.expectEqualStrings(&r_zeroed.weights_sha256, &r_dead.weights_sha256);
}

test "fitq2-convert honors --hout for fused MoE experts" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const rlen = try tmp.dir.realPath(io, &pbuf);
    const root = pbuf[0..rlen];

    const in_dir = try std.fs.path.join(alloc, &.{ root, "in_moe_hout" });
    defer alloc.free(in_dir);
    const hout_dir = try std.fs.path.join(alloc, &.{ root, "hout_moe" });
    defer alloc.free(hout_dir);
    const out_no = try std.fs.path.join(alloc, &.{ root, "out_no_hout" });
    defer alloc.free(out_no);
    const out_yes = try std.fs.path.join(alloc, &.{ root, "out_with_hout" });
    defer alloc.free(out_yes);
    try Io.Dir.cwd().createDirPath(io, in_dir);
    try Io.Dir.cwd().createDirPath(io, hout_dir);

    const cfg_path = try std.fs.path.join(alloc, &.{ in_dir, "config.json" });
    defer alloc.free(cfg_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_path, .data = "{\"model_type\":\"qwen4_exp\",\"num_hidden_layers\":1,\"hidden_size\":16,\"vocab_size\":16}" });

    const sw = @import("safetensors_write");
    var prng = std.Random.DefaultPrng.init(0x2026_1230);
    const rng = prng.random();
    const e_cnt: usize = 2;
    const n_gu: usize = 32;
    const k_in: usize = 32;
    const gu_f32 = try alloc.alloc(f32, e_cnt * n_gu * k_in);
    defer alloc.free(gu_f32);
    for (gu_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;
    const in_st = try std.fs.path.join(alloc, &.{ in_dir, "model.safetensors" });
    defer alloc.free(in_st);
    const gu_sh = [_]usize{ e_cnt, n_gu, k_in };
    try sw.write(alloc, io, in_st, &.{
        .{ .name = "model.language_model.layers.0.mlp.experts.gate_up_proj.weight", .dtype = "F32", .shape = &gu_sh, .data = std.mem.sliceAsBytes(gu_f32) },
    });

    // Write strongly correlated SPD H2HT H_out for mlp.experts.gate_up_proj (32x32, crossing tile boundary 15<->16).
    const hname = "mlp.experts.gate_up_proj";
    const triu_len = (n_gu * (n_gu + 1)) / 2;
    const triu = try alloc.alloc(f32, triu_len);
    defer alloc.free(triu);
    var ti: usize = 0;
    for (0..n_gu) |i| {
        for (i..n_gu) |j| {
            triu[ti] = if (i == j)
                10.0
            else if (j == i + 16)
                7.0
            else
                0.0;
            ti += 1;
        }
    }
    var haw: std.Io.Writer.Allocating = .init(alloc);
    defer haw.deinit();
    try haw.writer.writeAll("H2HT");
    try haw.writer.writeInt(u32, 1, .little);
    try haw.writer.writeInt(u32, 1, .little);
    try haw.writer.writeInt(u32, hname.len, .little);
    try haw.writer.writeInt(u32, n_gu, .little);
    try haw.writer.writeInt(u32, 1, .little);
    try haw.writer.writeAll(hname);
    try haw.writer.writeAll(std.mem.sliceAsBytes(triu));
    const hbin_path = try std.fs.path.join(alloc, &.{ hout_dir, "layer000.bin" });
    defer alloc.free(hbin_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = hbin_path, .data = haw.written() });
    const hman_path = try std.fs.path.join(alloc, &.{ hout_dir, "manifest.json" });
    defer alloc.free(hman_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = hman_path, .data = "{\"files\":{\"layer000.bin\":\"\"}}" });

    const r_no = try convert(alloc, io, .{
        .input_dir = in_dir,
        .output_dir = out_no,
        .code = .fq2,
        .keep = 4,
        .rot_in = 1,
        .rot_out = 1,
        .shard_bytes = 0,
        .use_metal = false,
    });
    const r_yes = try convert(alloc, io, .{
        .input_dir = in_dir,
        .output_dir = out_yes,
        .code = .fq2,
        .keep = 4,
        .hout_dir = hout_dir,
        .rot_in = 1,
        .rot_out = 1,
        .shard_bytes = 0,
        .use_metal = false,
    });
    try std.testing.expect(!std.mem.eql(u8, &r_no.weights_sha256, &r_yes.weights_sha256));
}
