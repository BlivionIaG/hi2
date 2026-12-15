const std = @import("std");
const builtin = @import("builtin");
const util = @import("util");

pub const Vektor1Config = struct {
    layers: u32 = 12,
    heads: u32 = 12,
    kv_heads: u32 = 12,
    width: u32 = 768,
    head_dim: u32 = 64,
    vocab: u32 = 65536,
    context: u32 = 32768,
    mlp_fc: u32 = 4096,
    mlp_hidden: u32 = 2048,
    softcap: f32 = 15.0,
    attn_scale: f32 = 0.125,
    ln_eps: f32 = 1e-5,
    qk_norm_eps: f32 = 1e-6,
    rope_theta: f64 = 10000.0,
    rope_scale: f64 = 32.0,
    rope_pairs: u32 = 32,
    rope_orig_context: u32 = 1024,
    swa: u32 = 1024,
    swa_global_every: u32 = 4,
    has_x0_mix: bool = true,
    has_unet: bool = true,
    has_skipv1: bool = true,
    has_swiglu: bool = true,
    has_attn_gate: bool = true,
    canon: [5]bool = .{ true, true, true, true, true }, // q, k, v, o, m

    /// Canonical Vektor1-132M defaults (all architectural levers enabled).
    pub fn vektor1Defaults() Vektor1Config {
        return .{};
    }

    pub fn qDim(self: *const Vektor1Config) u32 {
        return self.heads * self.head_dim;
    }

    pub fn kvDim(self: *const Vektor1Config) u32 {
        return self.kv_heads * self.head_dim;
    }

    pub fn vRows(self: *const Vektor1Config, layer: u32) u32 {
        const kv_d = self.kvDim();
        return if (self.has_skipv1 and layer >= 1) kv_d / 2 else kv_d;
    }

    pub fn qkvRows(self: *const Vektor1Config, layer: u32) u32 {
        return self.qDim() + self.kvDim() + self.vRows(layer);
    }

    pub fn gateDims(self: *const Vektor1Config) u32 {
        return @min(@as(u32, 12), self.width);
    }

    pub fn isGlobalLayer(self: *const Vektor1Config, layer: u32) bool {
        if (self.swa == 0 or self.swa_global_every == 0) return true;
        return ((layer + 1) % self.swa_global_every) == 0;
    }

    pub fn unetSkips(self: *const Vektor1Config) u32 {
        if (!self.has_unet or self.layers == 0) return 0;
        return (self.layers - 1) / 2;
    }

    pub fn unetInto(self: *const Vektor1Config, layer: u32) ?u32 {
        const skips = self.unetSkips();
        if (layer >= self.layers) return null;
        const k = self.layers - 1 - layer;
        return if (k < skips) k else null;
    }

    pub fn validate(self: *const Vektor1Config) !void {
        if (self.layers == 0 or self.heads == 0 or self.kv_heads == 0 or self.head_dim == 0 or self.vocab == 0) {
            return error.InvalidConfig;
        }
        if (self.heads % self.kv_heads != 0) return error.InvalidConfig;
        if (self.head_dim % 2 != 0) return error.InvalidConfig;
        if (self.width != self.qDim()) return error.InvalidConfig;
        if (self.has_skipv1 and self.layers > 1 and (self.kv_heads % 2 != 0)) return error.InvalidConfig;
        if (self.has_swiglu) {
            if (self.mlp_fc != 2 * self.mlp_hidden) return error.InvalidConfig;
        } else {
            if (self.mlp_fc != self.mlp_hidden) return error.InvalidConfig;
        }
    }
};

fn readConfigFileAlloc(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    if (builtin.os.tag == .linux) {
        return util.common.readFileMalloc(allocator, path, 4 * 1024 * 1024);
    }
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    return std.Io.Dir.cwd().readFileAlloc(threaded.io(), path, allocator, .limited(4 * 1024 * 1024));
}

fn jsonU32(obj: std.json.ObjectMap, key: []const u8, default: ?u32) !u32 {
    const val = obj.get(key) orelse return default orelse error.MissingConfigField;
    return switch (val) {
        .integer => |v| if (v >= 0 and v <= std.math.maxInt(u32)) @intCast(v) else error.InvalidConfigField,
        .float => |v| if (v >= 0.0) @intFromFloat(v) else error.InvalidConfigField,
        else => error.InvalidConfigField,
    };
}

fn jsonF64(obj: std.json.ObjectMap, key: []const u8, default: ?f64) !f64 {
    const val = obj.get(key) orelse return default orelse error.MissingConfigField;
    return switch (val) {
        .float => |v| v,
        .integer => |v| @floatFromInt(v),
        else => error.InvalidConfigField,
    };
}

fn jsonBool(obj: std.json.ObjectMap, key: []const u8, default: bool) !bool {
    const val = obj.get(key) orelse return default;
    return switch (val) {
        .bool => |b| b,
        else => error.InvalidConfigField,
    };
}

pub fn parseConfigJson(allocator: std.mem.Allocator, raw: []const u8) !Vektor1Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();

    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidConfigField,
    };
    const cfg_val = root.get("config") orelse parsed.value;
    const c = switch (cfg_val) {
        .object => |o| o,
        else => return error.InvalidConfigField,
    };
    const lv_val = c.get("levers") orelse return error.MissingConfigField;
    const lv = switch (lv_val) {
        .object => |o| o,
        else => return error.InvalidConfigField,
    };

    var canon_mask: [5]bool = @splat(false);
    if (c.get("canon")) |cv| {
        const arr = switch (cv) {
            .array => |a| a,
            else => return error.InvalidConfigField,
        };
        for (arr.items) |item| {
            const s = switch (item) {
                .string => |str| str,
                else => return error.InvalidConfigField,
            };
            if (std.mem.eql(u8, s, "q")) canon_mask[0] = true;
            if (std.mem.eql(u8, s, "k")) canon_mask[1] = true;
            if (std.mem.eql(u8, s, "v")) canon_mask[2] = true;
            if (std.mem.eql(u8, s, "o")) canon_mask[3] = true;
            if (std.mem.eql(u8, s, "m")) canon_mask[4] = true;
        }
    }

    const cfg: Vektor1Config = .{
        .layers = try jsonU32(c, "layers", null),
        .heads = try jsonU32(c, "heads", null),
        .kv_heads = try jsonU32(c, "kv_heads", null),
        .width = try jsonU32(c, "width", null),
        .head_dim = try jsonU32(c, "head_dim", null),
        .vocab = try jsonU32(c, "vocab", null),
        .context = try jsonU32(c, "context", 1024),
        .mlp_fc = try jsonU32(c, "mlp_fc", null),
        .mlp_hidden = try jsonU32(c, "mlp_hidden", null),
        .softcap = @floatCast(try jsonF64(c, "softcap", 15.0)),
        .attn_scale = @floatCast(try jsonF64(c, "attn_scale", 0.125)),
        .ln_eps = @floatCast(try jsonF64(c, "ln_eps", 1e-5)),
        .qk_norm_eps = @floatCast(try jsonF64(c, "qk_norm_eps", 1e-6)),
        .rope_theta = try jsonF64(c, "rope_theta", 10000.0),
        .rope_scale = try jsonF64(c, "rope_scale", 1.0),
        .rope_pairs = try jsonU32(c, "rope_pairs", 32),
        .rope_orig_context = try jsonU32(c, "rope_orig_context", 1024),
        .swa = try jsonU32(c, "swa", 1024),
        .swa_global_every = try jsonU32(c, "swa_global_every", 4),
        .has_x0_mix = try jsonBool(lv, "x0_mix", false),
        .has_unet = try jsonBool(lv, "unet", false),
        .has_skipv1 = try jsonBool(lv, "skipv1", false),
        .has_swiglu = try jsonBool(lv, "swiglu", false),
        .has_attn_gate = try jsonBool(lv, "attn_gate", false),
        .canon = canon_mask,
    };
    try cfg.validate();
    return cfg;
}

pub fn loadConfigJson(allocator: std.mem.Allocator, model_dir: []const u8) !Vektor1Config {
    const path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(path);
    const raw = try readConfigFileAlloc(allocator, path);
    defer allocator.free(raw);
    return parseConfigJson(allocator, raw);
}

test "vektor1 defaults, SWA schedule, and U-Net skip mapping" {
    const cfg = Vektor1Config.vektor1Defaults();
    try cfg.validate();

    try std.testing.expectEqual(@as(u32, 12), cfg.layers);
    try std.testing.expectEqual(@as(u32, 768), cfg.width);
    try std.testing.expectEqual(@as(u32, 65536), cfg.vocab);
    try std.testing.expectEqual(@as(u32, 32768), cfg.context);
    try std.testing.expectEqual(@as(u32, 5), cfg.unetSkips());
    for (0..7) |l| {
        try std.testing.expectEqual(@as(?u32, null), cfg.unetInto(@intCast(l)));
    }
    try std.testing.expectEqual(@as(?u32, 4), cfg.unetInto(7));
    try std.testing.expectEqual(@as(?u32, 3), cfg.unetInto(8));
    try std.testing.expectEqual(@as(?u32, 2), cfg.unetInto(9));
    try std.testing.expectEqual(@as(?u32, 1), cfg.unetInto(10));
    try std.testing.expectEqual(@as(?u32, 0), cfg.unetInto(11));

    try std.testing.expect(!cfg.isGlobalLayer(0));
    try std.testing.expect(!cfg.isGlobalLayer(1));
    try std.testing.expect(!cfg.isGlobalLayer(2));
    try std.testing.expect(cfg.isGlobalLayer(3));
    try std.testing.expect(!cfg.isGlobalLayer(4));
    try std.testing.expect(cfg.isGlobalLayer(7));
    try std.testing.expect(cfg.isGlobalLayer(11));

    try std.testing.expectEqual(@as(u32, 2304), cfg.qkvRows(0));
    try std.testing.expectEqual(@as(u32, 1920), cfg.qkvRows(1));
}

test "parseConfigJson supports nested hix1 config.json and flat format" {
    const nested =
        \\{
        \\  "config": {
        \\    "layers": 12,
        \\    "heads": 12,
        \\    "kv_heads": 12,
        \\    "width": 768,
        \\    "head_dim": 64,
        \\    "vocab": 65536,
        \\    "context": 32768,
        \\    "mlp_fc": 4096,
        \\    "mlp_hidden": 2048,
        \\    "softcap": 15.0,
        \\    "attn_scale": 0.125,
        \\    "ln_eps": 1e-5,
        \\    "qk_norm_eps": 1e-6,
        \\    "rope_theta": 10000.0,
        \\    "rope_scale": 32.0,
        \\    "rope_pairs": 32,
        \\    "rope_orig_context": 1024,
        \\    "swa": 1024,
        \\    "swa_global_every": 4,
        \\    "levers": {
        \\      "x0_mix": true,
        \\      "unet": true,
        \\      "skipv1": true,
        \\      "swiglu": true,
        \\      "attn_gate": true
        \\    },
        \\    "canon": ["q", "k", "v", "o", "m"]
        \\  }
        \\}
    ;
    const c1 = try parseConfigJson(std.testing.allocator, nested);
    try std.testing.expectEqual(Vektor1Config.vektor1Defaults(), c1);

    const flat_partial =
        \\{
        \\  "layers": 4,
        \\  "heads": 4,
        \\  "kv_heads": 2,
        \\  "width": 256,
        \\  "head_dim": 64,
        \\  "vocab": 512,
        \\  "mlp_fc": 512,
        \\  "mlp_hidden": 256,
        \\  "levers": {
        \\    "x0_mix": true,
        \\    "swiglu": true
        \\  },
        \\  "canon": ["q", "m"]
        \\}
    ;
    const c2 = try parseConfigJson(std.testing.allocator, flat_partial);
    try std.testing.expectEqual(@as(u32, 4), c2.layers);
    try std.testing.expectEqual(@as(u32, 2), c2.kv_heads);
    try std.testing.expectEqual(@as(u32, 1024), c2.context);
    try std.testing.expectEqual(@as(f64, 1.0), c2.rope_scale);
    try std.testing.expect(c2.has_x0_mix);
    try std.testing.expect(!c2.has_unet);
    try std.testing.expect(!c2.has_skipv1);
    try std.testing.expect(c2.has_swiglu);
    try std.testing.expect(!c2.has_attn_gate);
    try std.testing.expectEqual([5]bool{ true, false, false, false, true }, c2.canon);
}
