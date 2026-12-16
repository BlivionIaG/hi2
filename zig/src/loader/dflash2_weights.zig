const std = @import("std");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const arena_mod = @import("../mem/arena.zig");
const st = @import("safetensors.zig");
const st_dir = @import("safetensors_dir.zig");

pub const MAX_TARGET_LAYERS: usize = 8;

pub const DFlash2Config = struct {
    hidden_size: u32 = 2048,
    intermediate_size: u32 = 6144,
    num_hidden_layers: u32 = 5,
    num_attention_heads: u32 = 16,
    num_key_value_heads: u32 = 2,
    head_dim: u32 = 128,
    sliding_window: u32 = 2048,
    vocab_size: u32 = 248320,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10_000_000.0,
    is_causal: bool = true,
    block_size: u32 = 8,
    mask_token_id: u32 = 248077,
    conv_kernel_size: u32 = 2,
    conv_group_size: u32 = 16,
    selector_rank: u32 = 256,
    selector_top_k: u32 = 16,
    output_multiplier: f32 = 1.0,
    final_logit_softcapping: f32 = 0.0,
    input_embedding_scale: f32 = 1.0,
    target_layer_ids: [MAX_TARGET_LAYERS]u32 = .{ 19, 23, 27, 31, 35, 0, 0, 0 },
    num_target_layers: u32 = 5,

    pub fn numDraftTokens(self: DFlash2Config) u32 {
        return if (self.block_size > 1) self.block_size - 1 else 0;
    }

    pub fn convNumGroups(self: DFlash2Config) u32 {
        return self.hidden_size / self.conv_group_size;
    }

    pub fn convProjOutDim(self: DFlash2Config) u32 {
        return 2 * self.conv_kernel_size * self.convNumGroups();
    }

    pub fn loadFromFile(allocator: std.mem.Allocator, config_path: []const u8) !DFlash2Config {
        const bytes = try util.common.readFileMalloc(allocator, config_path, 4 * 1024 * 1024);
        defer allocator.free(bytes);
        return parseJson(allocator, bytes);
    }

    pub fn parseJson(allocator: std.mem.Allocator, json_bytes: []const u8) !DFlash2Config {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
        defer parsed.deinit();
        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidConfig,
        };

        var cfg = DFlash2Config{};
        if (getJsonU32(root, "hidden_size")) |v| cfg.hidden_size = v;
        if (getJsonU32(root, "intermediate_size")) |v| cfg.intermediate_size = v;
        if (getJsonU32(root, "num_hidden_layers")) |v| cfg.num_hidden_layers = v;
        if (getJsonU32(root, "num_attention_heads")) |v| cfg.num_attention_heads = v;
        if (getJsonU32(root, "num_key_value_heads")) |v| cfg.num_key_value_heads = v;
        if (getJsonU32(root, "head_dim")) |v| cfg.head_dim = v;
        if (getJsonU32(root, "sliding_window")) |v| cfg.sliding_window = v;
        if (getJsonU32(root, "draft_vocab_size") orelse getJsonU32(root, "vocab_size")) |v| cfg.vocab_size = v;
        if (getJsonF32(root, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
        if (getJsonF32(root, "rope_theta")) |v| cfg.rope_theta = v;
        if (getJsonBool(root, "is_causal")) |v| cfg.is_causal = v;
        if (getJsonU32(root, "block_size")) |v| cfg.block_size = v;

        if (root.get("rope_parameters")) |rp_val| {
            if (rp_val == .object) {
                if (getJsonF32(rp_val.object, "rope_theta")) |v| cfg.rope_theta = v;
            }
        }

        if (root.get("dflash_config")) |dc_val| {
            if (dc_val == .object) {
                const dc = dc_val.object;
                if (getJsonU32(dc, "block_size")) |v| cfg.block_size = v;
                if (getJsonU32(dc, "mask_token_id")) |v| cfg.mask_token_id = v;
                if (getJsonU32(dc, "conv_kernel_size")) |v| cfg.conv_kernel_size = v;
                if (getJsonU32(dc, "conv_group_size")) |v| cfg.conv_group_size = v;
                if (getJsonU32(dc, "selector_rank")) |v| cfg.selector_rank = v;
                if (getJsonU32(dc, "selector_top_k")) |v| cfg.selector_top_k = v;
                if (getJsonF32(dc, "output_multiplier")) |v| cfg.output_multiplier = v;
                if (getJsonF32(dc, "final_logit_softcapping")) |v| cfg.final_logit_softcapping = v;
                if (getJsonF32(dc, "input_embedding_scale")) |v| cfg.input_embedding_scale = v;
                if (getJsonBool(dc, "causal")) |v| cfg.is_causal = v;
                if (dc.get("target_layer_ids")) |tids_val| {
                    if (tids_val == .array) {
                        const arr = tids_val.array.items;
                        if (arr.len == 0 or arr.len > MAX_TARGET_LAYERS) return error.InvalidConfig;
                        for (arr, 0..) |item, i| {
                            cfg.target_layer_ids[i] = switch (item) {
                                .integer => |iv| @intCast(iv),
                                .float => |fv| @intFromFloat(fv),
                                else => return error.InvalidConfig,
                            };
                        }
                        cfg.num_target_layers = @intCast(arr.len);
                    }
                }
            }
        }

        if (cfg.block_size < 2 or cfg.hidden_size == 0 or cfg.conv_group_size == 0 or
            (cfg.hidden_size % cfg.conv_group_size) != 0 or cfg.conv_kernel_size != 2 or
            cfg.head_dim != 128 or cfg.selector_top_k == 0 or cfg.selector_top_k > 16 or
            cfg.selector_rank == 0 or cfg.selector_rank > 256)
        {
            return error.InvalidConfig;
        }
        return cfg;
    }
};

fn getJsonU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .integer => |iv| if (iv >= 0) @intCast(iv) else null,
        .float => |fv| if (fv >= 0) @intFromFloat(fv) else null,
        else => null,
    };
}

fn getJsonF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .integer => |iv| @floatFromInt(iv),
        .float => |fv| @floatCast(fv),
        else => null,
    };
}

fn getJsonBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .bool => |b| b,
        else => null,
    };
}

pub const DFlash2MatrixWeight = union(enum) {
    w8: struct {
        q_u8: arena_mod.VramSlice,
        row_scale: arena_mod.VramSlice,
    },
    f16: arena_mod.VramSlice,
};

pub const DFlash2Matrix = struct {
    data: DFlash2MatrixWeight,
    rows: u32,
    cols: u32,
};

pub const DFlash2LayerWeights = struct {
    input_layernorm: arena_mod.VramSlice,
    post_attention_layernorm: arena_mod.VramSlice,
    attn_conv_base: arena_mod.VramSlice,
    attn_conv_proj: DFlash2Matrix,
    q_proj: DFlash2Matrix,
    k_proj: DFlash2Matrix,
    v_proj: DFlash2Matrix,
    o_proj: DFlash2Matrix,
    q_norm: arena_mod.VramSlice,
    k_norm: arena_mod.VramSlice,
    mlp_conv_base: arena_mod.VramSlice,
    mlp_conv_proj: DFlash2Matrix,
    gate_proj: DFlash2Matrix,
    up_proj: DFlash2Matrix,
    down_proj: DFlash2Matrix,
};

pub const DFlash2Weights = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: DFlash2Config,
    use_w8a16: bool,
    arena: arena_mod.VramArena,
    fc: DFlash2Matrix,
    hidden_norm: arena_mod.VramSlice,
    norm: arena_mod.VramSlice,
    layers: []DFlash2LayerWeights,
    selector_hidden_proj: DFlash2Matrix,
    selector_pred_cb: DFlash2Matrix,
    selector_succ_cb: DFlash2Matrix,

    fn matBytes(rows: u64, cols: u64, use_w8: bool) u64 {
        if (use_w8) {
            return std.mem.alignForward(u64, rows * cols, 256) + 256 +
                std.mem.alignForward(u64, rows * 4, 256) + 256;
        }
        return std.mem.alignForward(u64, rows * cols * 2, 256) + 256;
    }

    pub fn computeWeightVramBytes(cfg: DFlash2Config, use_w8: bool) u64 {
        const H: u64 = cfg.hidden_size;
        const I: u64 = cfg.intermediate_size;
        const L: u64 = cfg.num_hidden_layers;
        const q_rows: u64 = @as(u64, cfg.num_attention_heads) * cfg.head_dim;
        const kv_rows: u64 = @as(u64, cfg.num_key_value_heads) * cfg.head_dim;
        const conv_proj_rows: u64 = cfg.convProjOutDim();
        const conv_base_elems: u64 = 2 * @as(u64, cfg.conv_kernel_size) * H;
        const R: u64 = cfg.selector_rank;
        const V: u64 = cfg.vocab_size;

        var total: u64 = 64 * 1024;
        // Global norms + per-layer norms + base_kernels (FP16)
        total += 2 * (std.mem.alignForward(u64, H * 2, 256) + 256); // hidden_norm, norm
        total += L * (2 * (std.mem.alignForward(u64, H * 2, 256) + 256) +
            2 * (std.mem.alignForward(u64, @as(u64, cfg.head_dim) * 2, 256) + 256) +
            2 * (std.mem.alignForward(u64, conv_base_elems * 2, 256) + 256));

        // Global fc + selector
        total += matBytes(H, @as(u64, cfg.num_target_layers) * H, use_w8);
        total += matBytes(R, H, use_w8);
        total += 2 * matBytes(V, R, use_w8);

        // Per-layer matrices
        const per_layer_mats =
            2 * matBytes(conv_proj_rows, H, use_w8) +
            matBytes(q_rows, H, use_w8) +
            matBytes(kv_rows, H, use_w8) +
            matBytes(kv_rows, H, use_w8) +
            matBytes(H, q_rows, use_w8) +
            2 * matBytes(I, H, use_w8) +
            matBytes(H, I, use_w8);
        total += L * per_layer_mats;
        return total;
    }

    pub fn resolveUseW8A16() bool {
        return !util.env.getDFlash2Fp16();
    }

    pub fn load(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        model_spec: []const u8,
        target_hidden_size: u32,
        target_vocab_size: u32,
    ) !DFlash2Weights {
        const paths = try resolveSpecPaths(allocator, model_spec);
        defer paths.deinit(allocator);

        var cfg = if (paths.config_path) |cp|
            try DFlash2Config.loadFromFile(allocator, cp)
        else
            DFlash2Config{};

        if (cfg.hidden_size != target_hidden_size) return error.ShapeMismatch;
        if (cfg.vocab_size > target_vocab_size) return error.ShapeMismatch;

        var sf = try st.SafetensorsFile.open(allocator, paths.safetensors_path);
        defer sf.deinit();

        const use_w8 = resolveUseW8A16();
        const vram_bytes = computeWeightVramBytes(cfg, use_w8);
        var arena = try arena_mod.VramArena.init(device, dev_idx, vram_bytes, mem_kind);
        errdefer arena.deinit(device);

        const H: usize = cfg.hidden_size;
        const I: usize = cfg.intermediate_size;
        const L: usize = cfg.num_hidden_layers;
        const q_rows: usize = @as(usize, cfg.num_attention_heads) * cfg.head_dim;
        const kv_rows: usize = @as(usize, cfg.num_key_value_heads) * cfg.head_dim;
        const conv_proj_rows: usize = cfg.convProjOutDim();
        const conv_base_elems: usize = 2 * @as(usize, cfg.conv_kernel_size) * H;
        const fc_in_cols: usize = @as(usize, cfg.num_target_layers) * H;
        const R: usize = cfg.selector_rank;
        const V: usize = cfg.vocab_size;

        const layers = try allocator.alloc(DFlash2LayerWeights, L);
        errdefer allocator.free(layers);

        const fc = try uploadMatrix(allocator, device, &arena, &sf, "fc.weight", H, fc_in_cols, use_w8);
        const hidden_norm = try uploadF16Vec(allocator, device, &arena, &sf, "hidden_norm.weight", H);
        const norm = try uploadF16Vec(allocator, device, &arena, &sf, "norm.weight", H);

        var nbuf: [128]u8 = undefined;
        for (0..L) |l| {
            layers[l] = .{
                .input_layernorm = try uploadF16Vec(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.input_layernorm.weight", .{l}),
                    H,
                ),
                .post_attention_layernorm = try uploadF16Vec(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l}),
                    H,
                ),
                .attn_conv_base = try uploadF16Vec(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_conv.base_kernel", .{l}),
                    conv_base_elems,
                ),
                .attn_conv_proj = try uploadMatrix(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_conv.kernel_projection.weight", .{l}),
                    conv_proj_rows,
                    H,
                    use_w8,
                ),
                .q_proj = try uploadMatrix(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj.weight", .{l}),
                    q_rows,
                    H,
                    use_w8,
                ),
                .k_proj = try uploadMatrix(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj.weight", .{l}),
                    kv_rows,
                    H,
                    use_w8,
                ),
                .v_proj = try uploadMatrix(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj.weight", .{l}),
                    kv_rows,
                    H,
                    use_w8,
                ),
                .o_proj = try uploadMatrix(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj.weight", .{l}),
                    H,
                    q_rows,
                    use_w8,
                ),
                .q_norm = try uploadF16Vec(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_norm.weight", .{l}),
                    cfg.head_dim,
                ),
                .k_norm = try uploadF16Vec(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_norm.weight", .{l}),
                    cfg.head_dim,
                ),
                .mlp_conv_base = try uploadF16Vec(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_conv.base_kernel", .{l}),
                    conv_base_elems,
                ),
                .mlp_conv_proj = try uploadMatrix(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}),
                    conv_proj_rows,
                    H,
                    use_w8,
                ),
                .gate_proj = try uploadMatrix(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate_proj.weight", .{l}),
                    I,
                    H,
                    use_w8,
                ),
                .up_proj = try uploadMatrix(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.up_proj.weight", .{l}),
                    I,
                    H,
                    use_w8,
                ),
                .down_proj = try uploadMatrix(
                    allocator,
                    device,
                    &arena,
                    &sf,
                    try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.down_proj.weight", .{l}),
                    H,
                    I,
                    use_w8,
                ),
            };
        }

        const selector_hidden_proj = try uploadMatrix(allocator, device, &arena, &sf, "candidate_selector.hidden_projection.weight", R, H, use_w8);
        const selector_pred_cb = try uploadMatrix(allocator, device, &arena, &sf, "candidate_selector.predecessor_codebook", V, R, use_w8);
        const selector_succ_cb = try uploadMatrix(allocator, device, &arena, &sf, "candidate_selector.successor_codebook", V, R, use_w8);

        return .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .use_w8a16 = use_w8,
            .arena = arena,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .layers = layers,
            .selector_hidden_proj = selector_hidden_proj,
            .selector_pred_cb = selector_pred_cb,
            .selector_succ_cb = selector_succ_cb,
        };
    }

    pub fn deinit(self: *DFlash2Weights) void {
        self.allocator.free(self.layers);
        self.arena.deinit(self.device);
    }
};

pub const ResolvedPaths = struct {
    safetensors_path: []u8,
    config_path: ?[]u8,

    pub fn deinit(self: ResolvedPaths, allocator: std.mem.Allocator) void {
        allocator.free(self.safetensors_path);
        if (self.config_path) |cp| allocator.free(cp);
    }
};

fn fileExists(allocator: std.mem.Allocator, path: []const u8) bool {
    const z = allocator.alloc(u8, path.len + 1) catch return false;
    defer allocator.free(z);
    @memcpy(z[0..path.len], path);
    z[path.len] = 0;
    const z_ptr: [*:0]const u8 = @ptrCast(z.ptr);
    if (std.c.fopen(z_ptr, "rb")) |fp| {
        _ = std.c.fclose(fp);
        return true;
    }
    return false;
}

pub fn resolveSpecPaths(allocator: std.mem.Allocator, model_spec: []const u8) !ResolvedPaths {
    const trimmed = std.mem.trimEnd(u8, model_spec, "/");
    if (std.mem.endsWith(u8, trimmed, ".safetensors")) {
        const st_dup = try allocator.dupe(u8, trimmed);
        errdefer allocator.free(st_dup);
        var cfg_opt: ?[]u8 = null;
        if (std.mem.lastIndexOfScalar(u8, trimmed, '/')) |slash| {
            const dir = if (slash == 0) "/" else trimmed[0..slash];
            const cand = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir});
            if (fileExists(allocator, cand)) {
                cfg_opt = cand;
            } else {
                allocator.free(cand);
            }
        }
        return .{ .safetensors_path = st_dup, .config_path = cfg_opt };
    }

    const st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{trimmed});
    errdefer allocator.free(st_path);
    const cfg_cand = try std.fmt.allocPrint(allocator, "{s}/config.json", .{trimmed});
    errdefer allocator.free(cfg_cand);
    const has_cfg = fileExists(allocator, cfg_cand);
    if (!has_cfg) allocator.free(cfg_cand);
    return .{
        .safetensors_path = st_path,
        .config_path = if (has_cfg) cfg_cand else null,
    };
}

fn lookupTensorReq(sf: *const st.SafetensorsFile, name: []const u8) !struct { meta: *const st.TensorMeta, bytes: []const u8 } {
    const tm = sf.getTensor(name) orelse {
        std.debug.print("Missing DFlash2 tensor '{s}'\n", .{name});
        return error.MissingTensor;
    };
    return .{ .meta = tm, .bytes = sf.tensorBytes(tm) };
}

fn uploadF16Vec(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    sf: *const st.SafetensorsFile,
    name: []const u8,
    expected_elems: usize,
) !arena_mod.VramSlice {
    const res = try lookupTensorReq(sf, name);
    if (res.meta.numel() != expected_elems) return error.ShapeMismatch;
    const f16_bytes = try st_dir.tensorBytesConverted(allocator, .{ .meta = res.meta, .bytes = res.bytes }, .f16);
    defer allocator.free(f16_bytes);
    const sl = try arena.alloc(@max(f16_bytes.len, 64), 256);
    try arena.copyIn(device, sl, f16_bytes);
    return sl;
}

fn readElemAsF32(dtype: st.DType, raw: []const u8, idx: usize) !f32 {
    return switch (dtype) {
        .bf16 => util.common.bf16BitsToF32(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)))),
        .f32 => @bitCast(std.mem.readInt(u32, raw[idx * 4 ..][0..4], .little)),
        else => error.UnsupportedDTypeConversion,
    };
}

fn uploadMatrix(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    sf: *const st.SafetensorsFile,
    name: []const u8,
    rows: usize,
    cols: usize,
    use_w8: bool,
) !DFlash2Matrix {
    const res = try lookupTensorReq(sf, name);
    if (res.meta.ndim != 2 or res.meta.shape[0] != rows or res.meta.shape[1] != cols) {
        std.debug.print("DFlash2 shape mismatch on '{s}': expected [{d}, {d}], got [{d}, {d}]\n", .{
            name, rows, cols, res.meta.shape[0], res.meta.shape[1],
        });
        return error.ShapeMismatch;
    }

    if (!use_w8) {
        const f16_bytes = try st_dir.tensorBytesConverted(allocator, .{ .meta = res.meta, .bytes = res.bytes }, .f16);
        defer allocator.free(f16_bytes);
        const sl = try arena.alloc(@max(f16_bytes.len, 64), 256);
        try arena.copyIn(device, sl, f16_bytes);
        return .{
            .data = .{ .f16 = sl },
            .rows = @intCast(rows),
            .cols = @intCast(cols),
        };
    }

    const q_u8 = try allocator.alignedAlloc(u8, .fromByteUnits(64), rows * cols);
    defer allocator.free(q_u8);
    const scales = try allocator.alignedAlloc(f32, .fromByteUnits(64), rows);
    defer allocator.free(scales);

    for (0..rows) |r| {
        const row_off = r * cols;
        var max_abs: f32 = 0.0;
        for (0..cols) |c| {
            const v = try readElemAsF32(res.meta.dtype, res.bytes, row_off + c);
            const av = @abs(v);
            if (av > max_abs) max_abs = av;
        }
        const scale: f32 = if (max_abs > 0.0) max_abs / 127.0 else 1.0;
        const inv_scale: f32 = 1.0 / scale;
        scales[r] = scale;
        for (0..cols) |c| {
            const v = try readElemAsF32(res.meta.dtype, res.bytes, row_off + c);
            const q_i = @as(i32, @intFromFloat(@round(v * inv_scale)));
            const q_clamped = @max(@as(i32, -127), @min(@as(i32, 127), q_i));
            q_u8[row_off + c] = @intCast(q_clamped + 128);
        }
    }

    const q_sl = try arena.alloc(@max(q_u8.len, 64), 256);
    try arena.copyIn(device, q_sl, q_u8);
    const sc_bytes = std.mem.sliceAsBytes(scales);
    const sc_sl = try arena.alloc(@max(sc_bytes.len, 64), 256);
    try arena.copyIn(device, sc_sl, sc_bytes);

    return .{
        .data = .{ .w8 = .{ .q_u8 = q_sl, .row_scale = sc_sl } },
        .rows = @intCast(rows),
        .cols = @intCast(cols),
    };
}

test "DFlash2Config parses RadixArk Qwen4-35B-A3B-Dflash2 schema" {
    const sample =
        \\{
        \\  "hidden_size": 2048,
        \\  "vocab_size": 248320,
        \\  "draft_vocab_size": 248320,
        \\  "num_hidden_layers": 5,
        \\  "intermediate_size": 6144,
        \\  "rms_norm_eps": 1e-6,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 128,
        \\  "is_causal": true,
        \\  "sliding_window": 2048,
        \\  "rope_theta": 10000000,
        \\  "dflash_config": {
        \\    "block_size": 8,
        \\    "target_layer_ids": [19, 23, 27, 31, 35],
        \\    "mask_token_id": 248077,
        \\    "conv_kernel_size": 2,
        \\    "conv_group_size": 16,
        \\    "selector_rank": 256,
        \\    "selector_top_k": 16,
        \\    "output_multiplier": 1.0,
        \\    "final_logit_softcapping": null
        \\  }
        \\}
    ;
    const cfg = try DFlash2Config.parseJson(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(u32, 8), cfg.block_size);
    try std.testing.expectEqual(@as(u32, 7), cfg.numDraftTokens());
    try std.testing.expectEqual(@as(u32, 5), cfg.num_target_layers);
    try std.testing.expectEqualSlices(u32, &.{ 19, 23, 27, 31, 35 }, cfg.target_layer_ids[0..cfg.num_target_layers]);
    try std.testing.expectEqual(@as(u32, 512), cfg.convProjOutDim());
    try std.testing.expectEqual(@as(u32, 248077), cfg.mask_token_id);
    try std.testing.expectEqual(true, cfg.is_causal);
}
