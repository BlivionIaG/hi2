const std = @import("std");
const builtin = @import("builtin");
const util = @import("util");
const cfg_mod = @import("config.zig");
const cpu_isa = @import("../../cpu/isa.zig");
const cpu_pool = @import("../../cpu/pool.zig");
const st_dir_mod = @import("../../loader/safetensors_dir.zig");

pub const MAX_CHUNK_SEQ: u32 = 128;

pub const RopeTables = struct {
    cos: []f32, // [max_seq * hf]
    sin: []f32, // [max_seq * hf]
    hf: u32,
    max_seq: u32,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *RopeTables) void {
        self.allocator.free(self.cos);
        self.allocator.free(self.sin);
    }
};

/// Exact YaRN half-split RoPE table computation matching `BlivionIaG/hix1/src/model/vektor1.zig`.
pub fn computeYarnRopeTables(
    allocator: std.mem.Allocator,
    cfg: *const cfg_mod.Vektor1Config,
    max_seq: u32,
) !RopeTables {
    const hf: u32 = cfg.head_dim / 2;
    const n: usize = @as(usize, max_seq) * hf;
    const cos_buf = try allocator.alloc(f32, n);
    errdefer allocator.free(cos_buf);
    const sin_buf = try allocator.alloc(f32, n);
    errdefer allocator.free(sin_buf);

    const s = cfg.rope_scale;
    const temp: f64 = if (s > 1.0) 0.1 * @log(s) + 1.0 else 1.0;
    const orig_ctx: f64 = @floatFromInt(cfg.rope_orig_context);
    const hf_f: f64 = @floatFromInt(hf);

    const freqs = try allocator.alloc(f64, hf);
    defer allocator.free(freqs);
    for (0..hf) |i| {
        if (i >= cfg.rope_pairs) {
            freqs[i] = 0.0;
            continue;
        }
        var f = std.math.pow(f64, cfg.rope_theta, -@as(f64, @floatFromInt(i)) / hf_f);
        if (s > 1.0) {
            const r = orig_ctx * f / (2.0 * std.math.pi);
            const g: f64 = if (r <= 1.0) 0.0 else if (r >= 32.0) 1.0 else (r - 1.0) / 31.0;
            f = (1.0 - g) * (f / s) + g * f;
        }
        freqs[i] = f;
    }

    for (0..max_seq) |pos| {
        const pf: f64 = @floatFromInt(pos);
        for (0..hf) |i| {
            const ang = pf * freqs[i];
            const idx = pos * hf + i;
            cos_buf[idx] = @floatCast(temp * @cos(ang));
            sin_buf[idx] = @floatCast(temp * @sin(ang));
        }
    }

    return .{
        .cos = cos_buf,
        .sin = sin_buf,
        .hf = hf,
        .max_seq = max_seq,
        .allocator = allocator,
    };
}

pub const LayerWeights = struct {
    qkv_w: []u16 = &.{}, // [qkv_rows, width] F16
    attn_out_w: []u16 = &.{}, // [width, q_dim] F16
    fc_w: []u16 = &.{}, // [mlp_fc, width] F16
    proj_w: []u16 = &.{}, // [width, mlp_hidden] F16
    ln1_w: []f32 = &.{}, // [width]
    ln1_b: []f32 = &.{}, // [width]
    ln2_w: []f32 = &.{}, // [width]
    ln2_b: []f32 = &.{}, // [width]
    qkv_b: []f32 = &.{}, // [qkv_rows]
    attn_out_b: []f32 = &.{}, // [width]
    fc_b: []f32 = &.{}, // [mlp_fc]
    attn_gate_w: []f32 = &.{}, // [heads * gate_dims]
    canon_q: []f32 = &.{}, // [q_dim * 4]
    canon_k: []f32 = &.{}, // [kv_dim * 4]
    canon_v: []f32 = &.{}, // [v_rows * 4]
    canon_o: []f32 = &.{}, // [width * 4]
    canon_m: []f32 = &.{}, // [mlp_fc * 4]

    fn freeSlice(allocator: std.mem.Allocator, comptime T: type, s: []T) void {
        if (s.len > 0) allocator.free(s);
    }

    pub fn deinit(self: *LayerWeights, allocator: std.mem.Allocator) void {
        freeSlice(allocator, u16, self.qkv_w);
        freeSlice(allocator, u16, self.attn_out_w);
        freeSlice(allocator, u16, self.fc_w);
        freeSlice(allocator, u16, self.proj_w);
        freeSlice(allocator, f32, self.ln1_w);
        freeSlice(allocator, f32, self.ln1_b);
        freeSlice(allocator, f32, self.ln2_w);
        freeSlice(allocator, f32, self.ln2_b);
        freeSlice(allocator, f32, self.qkv_b);
        freeSlice(allocator, f32, self.attn_out_b);
        freeSlice(allocator, f32, self.fc_b);
        freeSlice(allocator, f32, self.attn_gate_w);
        freeSlice(allocator, f32, self.canon_q);
        freeSlice(allocator, f32, self.canon_k);
        freeSlice(allocator, f32, self.canon_v);
        freeSlice(allocator, f32, self.canon_o);
        freeSlice(allocator, f32, self.canon_m);
        self.* = .{};
    }
};

fn readF32LE(bytes: []const u8, idx: usize) f32 {
    return @bitCast(std.mem.readInt(u32, bytes[idx * 4 ..][0..4], .little));
}

fn readF16U16LE(bytes: []const u8, idx: usize) u16 {
    return std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little);
}

fn loadTensorAsF16(
    allocator: std.mem.Allocator,
    dir: *st_dir_mod.SafetensorsDir,
    name: []const u8,
    expected_elems: usize,
) ![]u16 {
    const res = try st_dir_mod.getTensorReq(dir, name);
    const n = res.meta.numel();
    if (n != expected_elems) return error.UnexpectedShape;
    const out = try allocator.alloc(u16, n);
    errdefer allocator.free(out);
    switch (res.meta.dtype) {
        .f16 => @memcpy(std.mem.sliceAsBytes(out), res.bytes),
        .bf16 => {
            for (0..n) |i| out[i] = util.common.bf16BitsToF16Bits(readF16U16LE(res.bytes, i));
        },
        .f32 => {
            for (0..n) |i| out[i] = @bitCast(@as(f16, @floatCast(readF32LE(res.bytes, i))));
        },
        else => return error.UnsupportedDType,
    }
    return out;
}

fn loadTensorAsF32(
    allocator: std.mem.Allocator,
    dir: *st_dir_mod.SafetensorsDir,
    name: []const u8,
    expected_elems: ?usize,
    required: bool,
) ![]f32 {
    const res_opt = try dir.getTensor(name);
    if (res_opt == null) {
        if (required) {
            std.debug.print("Missing required tensor in safetensors: {s}\n", .{name});
            return error.MissingTensor;
        }
        const n = expected_elems orelse return &.{};
        const z = try allocator.alloc(f32, n);
        @memset(z, 0.0);
        return z;
    }
    const res = res_opt.?;
    const n = res.meta.numel();
    if (expected_elems) |exp| {
        if (n != exp) return error.UnexpectedShape;
    }
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    switch (res.meta.dtype) {
        .f32 => @memcpy(std.mem.sliceAsBytes(out), res.bytes),
        .f16 => {
            for (0..n) |i| out[i] = util.common.f16BitsToF32(readF16U16LE(res.bytes, i));
        },
        .bf16 => {
            for (0..n) |i| out[i] = util.common.bf16BitsToF32(readF16U16LE(res.bytes, i));
        },
        else => return error.UnsupportedDType,
    }
    return out;
}

pub const Weights = struct {
    allocator: std.mem.Allocator,
    cfg: cfg_mod.Vektor1Config,
    wte: []u16 = &.{}, // [vocab, width] F16
    ln_f_w: []f32 = &.{}, // [width]
    ln_f_b: []f32 = &.{}, // [width]
    res_scalars: []f32 = &.{}, // [2 * layers + unetSkips] (or [3 * layers])
    layers: []LayerWeights = &.{},

    pub fn deinit(self: *Weights) void {
        for (self.layers) |*lw| lw.deinit(self.allocator);
        if (self.layers.len > 0) self.allocator.free(self.layers);
        if (self.res_scalars.len > 0) self.allocator.free(self.res_scalars);
        if (self.ln_f_b.len > 0) self.allocator.free(self.ln_f_b);
        if (self.ln_f_w.len > 0) self.allocator.free(self.ln_f_w);
        if (self.wte.len > 0) self.allocator.free(self.wte);
        self.layers = &.{};
        self.res_scalars = &.{};
        self.ln_f_b = &.{};
        self.ln_f_w = &.{};
        self.wte = &.{};
    }

    pub fn initZeroed(allocator: std.mem.Allocator, cfg: cfg_mod.Vektor1Config) !Weights {
        try cfg.validate();
        const L: usize = cfg.layers;
        const C: usize = cfg.width;
        const q_dim: usize = cfg.qDim();
        const kv_dim: usize = cfg.kvDim();
        const fc: usize = cfg.mlp_fc;
        const hid: usize = cfg.mlp_hidden;
        const gd: usize = cfg.gateDims();

        var w = Weights{
            .allocator = allocator,
            .cfg = cfg,
        };
        errdefer w.deinit();

        w.wte = try allocator.alloc(u16, @as(usize, cfg.vocab) * C);
        @memset(w.wte, 0);
        w.ln_f_w = try allocator.alloc(f32, C);
        @memset(w.ln_f_w, 1.0);
        w.ln_f_b = try allocator.alloc(f32, C);
        @memset(w.ln_f_b, 0.0);

        const rs_len = 2 * L + cfg.unetSkips();
        w.res_scalars = try allocator.alloc(f32, rs_len);
        for (0..L) |li| {
            w.res_scalars[li] = 1.0;
            w.res_scalars[L + li] = 0.0;
        }
        for (2 * L..rs_len) |gi| w.res_scalars[gi] = 0.0;

        w.layers = try allocator.alloc(LayerWeights, L);
        @memset(w.layers, .{});
        for (w.layers, 0..) |*lw, li| {
            const v_rows: usize = cfg.vRows(@intCast(li));
            const qkv_rows: usize = cfg.qkvRows(@intCast(li));
            lw.qkv_w = try allocator.alloc(u16, qkv_rows * C);
            lw.attn_out_w = try allocator.alloc(u16, C * q_dim);
            lw.fc_w = try allocator.alloc(u16, fc * C);
            lw.proj_w = try allocator.alloc(u16, C * hid);
            @memset(lw.qkv_w, 0);
            @memset(lw.attn_out_w, 0);
            @memset(lw.fc_w, 0);
            @memset(lw.proj_w, 0);

            lw.ln1_w = try allocator.alloc(f32, C);
            lw.ln1_b = try allocator.alloc(f32, C);
            lw.ln2_w = try allocator.alloc(f32, C);
            lw.ln2_b = try allocator.alloc(f32, C);
            @memset(lw.ln1_w, 1.0);
            @memset(lw.ln1_b, 0.0);
            @memset(lw.ln2_w, 1.0);
            @memset(lw.ln2_b, 0.0);

            lw.qkv_b = try allocator.alloc(f32, qkv_rows);
            lw.attn_out_b = try allocator.alloc(f32, C);
            lw.fc_b = try allocator.alloc(f32, fc);
            @memset(lw.qkv_b, 0.0);
            @memset(lw.attn_out_b, 0.0);
            @memset(lw.fc_b, 0.0);

            if (cfg.has_attn_gate) {
                lw.attn_gate_w = try allocator.alloc(f32, @as(usize, cfg.heads) * gd);
                @memset(lw.attn_gate_w, 0.0);
            }
            if (cfg.canon[0]) {
                lw.canon_q = try allocator.alloc(f32, q_dim * 4);
                @memset(lw.canon_q, 0.0);
            }
            if (cfg.canon[1]) {
                lw.canon_k = try allocator.alloc(f32, kv_dim * 4);
                @memset(lw.canon_k, 0.0);
            }
            if (cfg.canon[2]) {
                lw.canon_v = try allocator.alloc(f32, v_rows * 4);
                @memset(lw.canon_v, 0.0);
            }
            if (cfg.canon[3]) {
                lw.canon_o = try allocator.alloc(f32, C * 4);
                @memset(lw.canon_o, 0.0);
            }
            if (cfg.canon[4]) {
                lw.canon_m = try allocator.alloc(f32, fc * 4);
                @memset(lw.canon_m, 0.0);
            }
        }
        return w;
    }

    pub fn loadFromSafetensorsDir(
        allocator: std.mem.Allocator,
        cfg: cfg_mod.Vektor1Config,
        dir_path: []const u8,
    ) !Weights {
        try cfg.validate();
        var dir = try st_dir_mod.SafetensorsDir.open(allocator, dir_path);
        defer dir.deinit();

        const L: usize = cfg.layers;
        const C: usize = cfg.width;
        const q_dim: usize = cfg.qDim();
        const kv_dim: usize = cfg.kvDim();
        const fc: usize = cfg.mlp_fc;
        const hid: usize = cfg.mlp_hidden;
        const gd: usize = cfg.gateDims();

        var w = Weights{
            .allocator = allocator,
            .cfg = cfg,
        };
        errdefer w.deinit();

        w.wte = try loadTensorAsF16(allocator, &dir, "wte", @as(usize, cfg.vocab) * C);
        w.ln_f_w = try loadTensorAsF32(allocator, &dir, "ln_f.w", C, true);
        w.ln_f_b = try loadTensorAsF32(allocator, &dir, "ln_f.b", C, true);

        const need_rs = cfg.has_x0_mix or cfg.has_unet;
        if (need_rs) {
            w.res_scalars = try loadTensorAsF32(allocator, &dir, "residual_scalars", null, true);
            if (w.res_scalars.len < 2 * L + cfg.unetSkips()) return error.UnexpectedShape;
        }

        w.layers = try allocator.alloc(LayerWeights, L);
        @memset(w.layers, .{});

        var name_buf: [128]u8 = undefined;
        for (0..L) |li| {
            const lu: u32 = @intCast(li);
            const v_rows: usize = cfg.vRows(lu);
            const qkv_rows: usize = cfg.qkvRows(lu);
            const lw = &w.layers[li];

            lw.qkv_w = try loadTensorAsF16(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.qkv.w", .{li}), qkv_rows * C);
            lw.attn_out_w = try loadTensorAsF16(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.attn_out.w", .{li}), C * q_dim);
            lw.fc_w = try loadTensorAsF16(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.fc.w", .{li}), fc * C);
            lw.proj_w = try loadTensorAsF16(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.proj.w", .{li}), C * hid);

            lw.ln1_w = try loadTensorAsF32(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.ln1.w", .{li}), C, true);
            lw.ln1_b = try loadTensorAsF32(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.ln1.b", .{li}), C, true);
            lw.ln2_w = try loadTensorAsF32(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.ln2.w", .{li}), C, true);
            lw.ln2_b = try loadTensorAsF32(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.ln2.b", .{li}), C, true);

            lw.qkv_b = try loadTensorAsF32(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.qkv.b", .{li}), qkv_rows, false);
            lw.attn_out_b = try loadTensorAsF32(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.attn_out.b", .{li}), C, false);
            lw.fc_b = try loadTensorAsF32(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.fc.b", .{li}), fc, false);

            if (cfg.has_attn_gate) {
                lw.attn_gate_w = try loadTensorAsF32(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.attn_gate.w", .{li}), @as(usize, cfg.heads) * gd, true);
            }
            if (cfg.canon[0]) {
                lw.canon_q = try loadTensorAsF32(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.canon_q", .{li}), q_dim * 4, true);
            }
            if (cfg.canon[1]) {
                lw.canon_k = try loadTensorAsF32(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.canon_k", .{li}), kv_dim * 4, true);
            }
            if (cfg.canon[2]) {
                lw.canon_v = try loadTensorAsF32(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.canon_v", .{li}), v_rows * 4, true);
            }
            if (cfg.canon[3]) {
                lw.canon_o = try loadTensorAsF32(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.canon_o", .{li}), C * 4, true);
            }
            if (cfg.canon[4]) {
                lw.canon_m = try loadTensorAsF32(allocator, &dir, try std.fmt.bufPrint(&name_buf, "h.{d}.canon_m", .{li}), fc * 4, true);
            }
        }
        return w;
    }
};

pub const LayerKv = struct {
    k_cache: []u16 = &.{}, // [kv_heads * cap_slots * head_dim] F16
    v_cache: []u16 = &.{}, // [kv_heads * cap_slots * head_dim] F16
    kpos: []i32 = &.{}, // [cap_slots]
    canon_q: []f32 = &.{}, // [3 * q_dim]
    canon_k: []f32 = &.{}, // [3 * kv_dim]
    canon_v: []f32 = &.{}, // [3 * v_rows]
    canon_o: []f32 = &.{}, // [3 * width]
    canon_m: []f32 = &.{}, // [3 * mlp_fc]
    cap_slots: u32 = 0,
    window: u32 = 0,

    fn freeLayer(self: *LayerKv, allocator: std.mem.Allocator) void {
        if (self.k_cache.len > 0) allocator.free(self.k_cache);
        if (self.v_cache.len > 0) allocator.free(self.v_cache);
        if (self.kpos.len > 0) allocator.free(self.kpos);
        if (self.canon_q.len > 0) allocator.free(self.canon_q);
        if (self.canon_k.len > 0) allocator.free(self.canon_k);
        if (self.canon_v.len > 0) allocator.free(self.canon_v);
        if (self.canon_o.len > 0) allocator.free(self.canon_o);
        if (self.canon_m.len > 0) allocator.free(self.canon_m);
        self.* = .{};
    }
};

pub const KvState = struct {
    allocator: std.mem.Allocator,
    layers: []LayerKv,
    unet_bounds: [][]f32, // [unetSkips + 1][bound_cap * width]
    v1_buf: []f32, // [bound_cap * kv_dim]
    bound_cap: u32,
    pos: u32 = 0,
    max_seq: u32,

    pub fn init(allocator: std.mem.Allocator, cfg: *const cfg_mod.Vektor1Config, max_seq: u32) !KvState {
        const layers = try allocator.alloc(LayerKv, cfg.layers);
        @memset(layers, .{});
        const n_bounds: usize = cfg.unetSkips() + 1;
        const bounds = try allocator.alloc([]f32, n_bounds);
        @memset(bounds, &.{});

        var kv = KvState{
            .allocator = allocator,
            .layers = layers,
            .unet_bounds = bounds,
            .v1_buf = &.{},
            .bound_cap = 0,
            .pos = 0,
            .max_seq = max_seq,
        };
        errdefer kv.deinit();

        const c: usize = cfg.width;
        const q_dim: usize = cfg.qDim();
        const kv_dim: usize = cfg.kvDim();
        const kvh: usize = cfg.kv_heads;
        const d: usize = cfg.head_dim;
        const fc: usize = cfg.mlp_fc;

        for (0..cfg.layers) |li| {
            const lu: u32 = @intCast(li);
            const is_glob = cfg.isGlobalLayer(lu);
            const window: u32 = if (is_glob) 0 else cfg.swa;
            const cap_slots: u32 = if (is_glob) max_seq else @min(max_seq, cfg.swa + MAX_CHUNK_SEQ);
            const kv_elems: usize = kvh * cap_slots * d;
            const v_rows: usize = cfg.vRows(lu);

            kv.layers[li] = .{
                .k_cache = try allocator.alloc(u16, kv_elems),
                .v_cache = try allocator.alloc(u16, kv_elems),
                .kpos = try allocator.alloc(i32, cap_slots),
                .canon_q = if (cfg.canon[0]) try allocator.alloc(f32, 3 * q_dim) else &.{},
                .canon_k = if (cfg.canon[1]) try allocator.alloc(f32, 3 * kv_dim) else &.{},
                .canon_v = if (cfg.canon[2]) try allocator.alloc(f32, 3 * v_rows) else &.{},
                .canon_o = if (cfg.canon[3]) try allocator.alloc(f32, 3 * c) else &.{},
                .canon_m = if (cfg.canon[4]) try allocator.alloc(f32, 3 * fc) else &.{},
                .cap_slots = cap_slots,
                .window = window,
            };
        }

        try kv.ensureChunkCap(cfg, 1);
        kv.reset();
        return kv;
    }

    pub fn deinit(self: *KvState) void {
        for (self.layers) |*lk| lk.freeLayer(self.allocator);
        if (self.layers.len > 0) self.allocator.free(self.layers);
        for (self.unet_bounds) |b| {
            if (b.len > 0) self.allocator.free(b);
        }
        if (self.unet_bounds.len > 0) self.allocator.free(self.unet_bounds);
        if (self.v1_buf.len > 0) self.allocator.free(self.v1_buf);
        self.layers = &.{};
        self.unet_bounds = &.{};
        self.v1_buf = &.{};
    }

    pub fn ensureChunkCap(self: *KvState, cfg: *const cfg_mod.Vektor1Config, seq_len: u32) !void {
        if (seq_len <= self.bound_cap) return;
        const c: usize = cfg.width;
        const kv_dim: usize = cfg.kvDim();
        const new_v1 = try self.allocator.alloc(f32, @as(usize, seq_len) * kv_dim);
        errdefer self.allocator.free(new_v1);
        if (self.v1_buf.len > 0) self.allocator.free(self.v1_buf);
        self.v1_buf = new_v1;

        if (cfg.has_unet) {
            for (self.unet_bounds) |*b| {
                const nb = try self.allocator.alloc(f32, @as(usize, seq_len) * c);
                if (b.len > 0) self.allocator.free(b.*);
                b.* = nb;
            }
        }
        self.bound_cap = seq_len;
    }

    pub fn reset(self: *KvState) void {
        self.pos = 0;
        for (self.layers) |*lk| {
            @memset(lk.kpos, -1);
            @memset(lk.canon_q, 0.0);
            @memset(lk.canon_k, 0.0);
            @memset(lk.canon_v, 0.0);
            @memset(lk.canon_o, 0.0);
            @memset(lk.canon_m, 0.0);
        }
    }
};

// ---------------------------------------------------------------------------
// Reusable operator helpers (shared between Vektor1Engine and test_ops.zig)
// ---------------------------------------------------------------------------

const CANON_TILE: usize = 128;

const Canon4TileState = struct {
    b: [CANON_TILE]f32 = undefined,
    w0: [CANON_TILE]f32 = undefined,
    w1: [CANON_TILE]f32 = undefined,
    w2: [CANON_TILE]f32 = undefined,
    w3: [CANON_TILE]f32 = undefined,
    t3: [CANON_TILE]f32 = undefined,
    t2: [CANON_TILE]f32 = undefined,
    t1: [CANON_TILE]f32 = undefined,

    fn load(
        self: *Canon4TileState,
        w_canon: []const f32,
        bias: ?[]const f32,
        tail: []const f32,
        ch: usize,
        bias_off: usize,
        c0: usize,
        len: usize,
        enabled: bool,
    ) void {
        for (0..len) |i| {
            const c = c0 + i;
            self.b[i] = if (bias) |bv| bv[bias_off + c] else 0.0;
        }
        if (!enabled) return;
        for (0..len) |i| {
            const c = c0 + i;
            const wc = w_canon[c * 4 ..][0..4];
            self.w0[i] = wc[0];
            self.w1[i] = wc[1];
            self.w2[i] = wc[2];
            self.w3[i] = wc[3];
            self.t3[i] = tail[0 * ch + c];
            self.t2[i] = tail[1 * ch + c];
            self.t1[i] = tail[2 * ch + c];
        }
    }

    fn step(
        self: *Canon4TileState,
        src: []const f32,
        dst: []f32,
        comptime add_dst: bool,
        len: usize,
        enabled: bool,
    ) void {
        if (!enabled) {
            for (0..len) |i| {
                const y = src[i] + self.b[i];
                dst[i] = if (add_dst) dst[i] + y else y;
            }
            return;
        }
        for (0..len) |i| {
            const u = src[i];
            const y = u + (self.w0[i] * u + self.w1[i] * self.t1[i] + self.w2[i] * self.t2[i] + self.w3[i] * self.t3[i]) + self.b[i];
            dst[i] = if (add_dst) dst[i] + y else y;
            self.t3[i] = self.t2[i];
            self.t2[i] = self.t1[i];
            self.t1[i] = u;
        }
    }

    fn storeTail(self: *const Canon4TileState, tail: []f32, ch: usize, c0: usize, len: usize) void {
        for (0..len) |i| {
            const c = c0 + i;
            tail[0 * ch + c] = self.t3[i];
            tail[1 * ch + c] = self.t2[i];
            tail[2 * ch + c] = self.t1[i];
        }
    }
};

fn canon4Tile(
    comptime add_dst: bool,
    in_u: []const f32,
    w_canon: []const f32,
    bias: ?[]const f32,
    tail: []f32,
    out_y: []f32,
    seq_len: usize,
    stride_in: usize,
    in_off: usize,
    stride_out: usize,
    out_off: usize,
    ch: usize,
    bias_off: usize,
    enabled: bool,
    start: usize,
    end: usize,
) void {
    var c0 = start;
    while (c0 < end) {
        const len = @min(CANON_TILE, end - c0);
        var st: Canon4TileState = .{};
        st.load(w_canon, bias, tail, ch, bias_off, c0, len, enabled);
        for (0..seq_len) |s| {
            const src = in_u[s * stride_in + in_off + c0 ..][0..len];
            const dst = out_y[s * stride_out + out_off + c0 ..][0..len];
            st.step(src, dst, add_dst, len, enabled);
        }
        if (enabled) st.storeTail(tail, ch, c0, len);
        c0 += len;
    }
}

const CANON4_PAR_THRESHOLD: usize = 32768;

pub fn applyCanon4Bias(
    pool: *cpu_pool.ThreadPool,
    in_u: []const f32,
    w_canon: []const f32,
    bias: ?[]const f32,
    tail: []f32,
    out_y: []f32,
    seq_len: usize,
    stride_in: usize,
    in_off: usize,
    stride_out: usize,
    out_off: usize,
    ch: usize,
    bias_off: usize,
    enabled: bool,
) void {
    if (seq_len == 0 or ch == 0) return;
    const Ctx = struct {
        in_u: []const f32,
        w_canon: []const f32,
        bias: ?[]const f32,
        tail: []f32,
        out_y: []f32,
        seq_len: usize,
        stride_in: usize,
        in_off: usize,
        stride_out: usize,
        out_off: usize,
        ch: usize,
        bias_off: usize,
        enabled: bool,
    };
    const work = struct {
        fn run(ctx: Ctx, start: usize, end: usize) void {
            canon4Tile(
                false,
                ctx.in_u,
                ctx.w_canon,
                ctx.bias,
                ctx.tail,
                ctx.out_y,
                ctx.seq_len,
                ctx.stride_in,
                ctx.in_off,
                ctx.stride_out,
                ctx.out_off,
                ctx.ch,
                ctx.bias_off,
                ctx.enabled,
                start,
                end,
            );
        }
    }.run;
    const ctx = Ctx{
        .in_u = in_u,
        .w_canon = w_canon,
        .bias = bias,
        .tail = tail,
        .out_y = out_y,
        .seq_len = seq_len,
        .stride_in = stride_in,
        .in_off = in_off,
        .stride_out = stride_out,
        .out_off = out_off,
        .ch = ch,
        .bias_off = bias_off,
        .enabled = enabled,
    };
    if (seq_len * ch >= CANON4_PAR_THRESHOLD) {
        pool.parallelForStatic(ch, ctx, work);
    } else {
        work(ctx, 0, ch);
    }
}

fn applyQkvCanon4Bias(
    pool: *cpu_pool.ThreadPool,
    qkv: []const f32,
    bias: ?[]const f32,
    w_q: []const f32,
    t_q: []f32,
    out_q: []f32,
    en_q: bool,
    q_dim: usize,
    w_k: []const f32,
    t_k: []f32,
    out_k: []f32,
    en_k: bool,
    kv_dim: usize,
    w_v: []const f32,
    t_v: []f32,
    out_v: []f32,
    en_v: bool,
    v_rows: usize,
    seq_len: usize,
) void {
    const qkv_rows = q_dim + kv_dim + v_rows;
    if (seq_len == 0 or qkv_rows == 0) return;
    const Ctx = struct {
        qkv: []const f32,
        bias: ?[]const f32,
        w_q: []const f32,
        t_q: []f32,
        out_q: []f32,
        en_q: bool,
        q_dim: usize,
        w_k: []const f32,
        t_k: []f32,
        out_k: []f32,
        en_k: bool,
        kv_dim: usize,
        w_v: []const f32,
        t_v: []f32,
        out_v: []f32,
        en_v: bool,
        v_rows: usize,
        seq_len: usize,
        qkv_rows: usize,
    };
    const work = struct {
        fn run(ctx: Ctx, start: usize, end: usize) void {
            const k_base = ctx.q_dim;
            const v_base = ctx.q_dim + ctx.kv_dim;
            if (start < k_base) {
                canon4Tile(false, ctx.qkv, ctx.w_q, ctx.bias, ctx.t_q, ctx.out_q, ctx.seq_len, ctx.qkv_rows, 0, ctx.q_dim, 0, ctx.q_dim, 0, ctx.en_q, start, @min(end, k_base));
            }
            if (end > k_base and start < v_base) {
                canon4Tile(false, ctx.qkv, ctx.w_k, ctx.bias, ctx.t_k, ctx.out_k, ctx.seq_len, ctx.qkv_rows, k_base, ctx.kv_dim, 0, ctx.kv_dim, k_base, ctx.en_k, @max(start, k_base) - k_base, @min(end, v_base) - k_base);
            }
            if (end > v_base) {
                canon4Tile(false, ctx.qkv, ctx.w_v, ctx.bias, ctx.t_v, ctx.out_v, ctx.seq_len, ctx.qkv_rows, v_base, ctx.v_rows, 0, ctx.v_rows, v_base, ctx.en_v, @max(start, v_base) - v_base, end - v_base);
            }
        }
    }.run;
    const ctx = Ctx{
        .qkv = qkv,
        .bias = bias,
        .w_q = w_q,
        .t_q = t_q,
        .out_q = out_q,
        .en_q = en_q,
        .q_dim = q_dim,
        .w_k = w_k,
        .t_k = t_k,
        .out_k = out_k,
        .en_k = en_k,
        .kv_dim = kv_dim,
        .w_v = w_v,
        .t_v = t_v,
        .out_v = out_v,
        .en_v = en_v,
        .v_rows = v_rows,
        .seq_len = seq_len,
        .qkv_rows = qkv_rows,
    };
    if (seq_len * qkv_rows >= CANON4_PAR_THRESHOLD) {
        pool.parallelForStatic(qkv_rows, ctx, work);
    } else {
        work(ctx, 0, qkv_rows);
    }
}

fn applyCanon4BiasAddResidual(
    pool: *cpu_pool.ThreadPool,
    in_u: []const f32,
    w_canon: []const f32,
    bias: ?[]const f32,
    tail: []f32,
    dst_x: []f32,
    seq_len: usize,
    ch: usize,
    enabled: bool,
) void {
    if (seq_len == 0 or ch == 0) return;
    const Ctx = struct {
        in_u: []const f32,
        w_canon: []const f32,
        bias: ?[]const f32,
        tail: []f32,
        dst_x: []f32,
        seq_len: usize,
        ch: usize,
        enabled: bool,
    };
    const work = struct {
        fn run(ctx: Ctx, start: usize, end: usize) void {
            canon4Tile(true, ctx.in_u, ctx.w_canon, ctx.bias, ctx.tail, ctx.dst_x, ctx.seq_len, ctx.ch, 0, ctx.ch, 0, ctx.ch, 0, ctx.enabled, start, end);
        }
    }.run;
    const ctx = Ctx{
        .in_u = in_u,
        .w_canon = w_canon,
        .bias = bias,
        .tail = tail,
        .dst_x = dst_x,
        .seq_len = seq_len,
        .ch = ch,
        .enabled = enabled,
    };
    if (seq_len * ch >= CANON4_PAR_THRESHOLD) {
        pool.parallelForStatic(ch, ctx, work);
    } else {
        work(ctx, 0, ch);
    }
}

fn applyCanon4BiasSwiglu(
    pool: *cpu_pool.ThreadPool,
    vt: *const cpu_isa.KernelVTable,
    in_u: []const f32,
    w_canon: []const f32,
    bias: ?[]const f32,
    tail: []f32,
    out_swiglu: []f32,
    seq_len: usize,
    hid: usize,
    enabled: bool,
) void {
    if (seq_len == 0 or hid == 0) return;
    const fc = hid * 2;
    const Ctx = struct {
        vt: *const cpu_isa.KernelVTable,
        in_u: []const f32,
        w_canon: []const f32,
        bias: ?[]const f32,
        tail: []f32,
        out_swiglu: []f32,
        seq_len: usize,
        hid: usize,
        fc: usize,
        enabled: bool,
    };
    const work = struct {
        fn run(ctx: Ctx, start: usize, end: usize) void {
            var c0 = start;
            while (c0 < end) {
                const len = @min(CANON_TILE, end - c0);
                var gate_st: Canon4TileState = .{};
                var up_st: Canon4TileState = .{};
                gate_st.load(ctx.w_canon, ctx.bias, ctx.tail, ctx.fc, 0, c0, len, ctx.enabled);
                up_st.load(ctx.w_canon, ctx.bias, ctx.tail, ctx.fc, 0, ctx.hid + c0, len, ctx.enabled);
                var g_buf: [CANON_TILE]f32 = undefined;
                var u_buf: [CANON_TILE]f32 = undefined;
                for (0..ctx.seq_len) |s| {
                    const row = ctx.in_u[s * ctx.fc ..][0..ctx.fc];
                    gate_st.step(row[c0..][0..len], g_buf[0..len], false, len, ctx.enabled);
                    up_st.step(row[ctx.hid + c0 ..][0..len], u_buf[0..len], false, len, ctx.enabled);
                    ctx.vt.swiglu_f32(&g_buf, &u_buf, ctx.out_swiglu[s * ctx.hid + c0 ..].ptr, len);
                }
                if (ctx.enabled) {
                    gate_st.storeTail(ctx.tail, ctx.fc, c0, len);
                    up_st.storeTail(ctx.tail, ctx.fc, ctx.hid + c0, len);
                }
                c0 += len;
            }
        }
    }.run;
    const ctx = Ctx{
        .vt = vt,
        .in_u = in_u,
        .w_canon = w_canon,
        .bias = bias,
        .tail = tail,
        .out_swiglu = out_swiglu,
        .seq_len = seq_len,
        .hid = hid,
        .fc = fc,
        .enabled = enabled,
    };
    if (seq_len * hid >= 2048) {
        pool.parallelForStatic(hid, ctx, work);
    } else {
        work(ctx, 0, hid);
    }
}

pub fn applyQkNormHead(
    vt: *const cpu_isa.KernelVTable,
    vec: []f32,
    scale: f32,
    eps: f32,
) void {
    const sq = vt.dot_f32_f32(vec.ptr, vec.ptr, vec.len);
    const inv = scale / @sqrt(sq / @as(f32, @floatFromInt(vec.len)) + eps);
    for (vec) |*v| v.* *= inv;
}

/// Half-split YaRN RoPE matching `hix1_qkv_post_kv_write_f16kv` (`+sin` on first half, `-sin` on second).
pub fn applyYarnRopeHead(vec: []f32, cos_row: []const f32, sin_row: []const f32) void {
    const hf = vec.len / 2;
    for (0..hf) |d| {
        const a = vec[d];
        const b = vec[d + hf];
        const cs = cos_row[d];
        const sn = sin_row[d];
        vec[d] = a * cs + b * sn;
        vec[d + hf] = b * cs - a * sn;
    }
}

/// Tiled online-softmax attention + AttnGate for one `(s, head)` query using F16 KV cache.
pub fn runAttentionHead(
    vt: *const cpu_isa.KernelVTable,
    q_head: []const f32,
    k_cache_head: []const u16,
    v_cache_head: []const u16,
    kpos: []const i32,
    ln1_row: ?[]const f32,
    attn_gate_w_head: ?[]const f32,
    out_head: []f32,
    qi: u32,
    active_slots: u32,
    window: u32,
    head_dim: u32,
    inv_sqrt_d: f32,
) void {
    @memset(out_head, 0.0);
    const qi_i32: i32 = @intCast(qi);
    const min_k: i32 = if (window == 0) -1 else qi_i32 - @as(i32, @intCast(window));

    var m_max: f32 = -std.math.inf(f32);
    var l_sum: f32 = 0.0;

    var tile_start: u32 = 0;
    while (tile_start < active_slots) : (tile_start += 256) {
        const tile_n = @min(@as(u32, 256), active_slots - tile_start);
        var scores: [256]f32 = undefined;
        var tile_max: f32 = -std.math.inf(f32);

        for (0..tile_n) |t| {
            const slot = tile_start + @as(u32, @intCast(t));
            const kj = kpos[slot];
            if (kj >= 0 and kj <= qi_i32 and (window == 0 or kj > min_k)) {
                const k_ptr: [*]const u16 = k_cache_head.ptr + @as(usize, slot) * head_dim;
                const sc = vt.dot_f32_f16(q_head.ptr, k_ptr, head_dim) * inv_sqrt_d;
                scores[t] = sc;
                if (sc > tile_max) tile_max = sc;
            } else {
                scores[t] = -std.math.inf(f32);
            }
        }

        if (tile_max == -std.math.inf(f32)) continue;
        const m_new = @max(m_max, tile_max);
        const alpha: f32 = if (l_sum > 0.0) @exp(m_max - m_new) else 0.0;
        if (alpha != 1.0 and l_sum > 0.0) {
            for (out_head) |*ov| ov.* *= alpha;
        }

        var tile_l: f32 = 0.0;
        for (0..tile_n) |t| {
            const sc = scores[t];
            if (sc != -std.math.inf(f32)) {
                const p = @exp(sc - m_new);
                tile_l += p;
                const slot = tile_start + @as(u32, @intCast(t));
                const v_ptr: [*]const u16 = v_cache_head.ptr + @as(usize, slot) * head_dim;
                vt.axpy_f16_to_f32(out_head.ptr, v_ptr, p, head_dim);
            }
        }
        l_sum = l_sum * alpha + tile_l;
        m_max = m_new;
    }

    const inv_l: f32 = if (l_sum > 0.0) (1.0 / l_sum) else 0.0;
    var gate: f32 = 1.0;
    if (attn_gate_w_head) |gw| {
        if (ln1_row) |lna| {
            const gd = vt.dot_f32_f32(lna.ptr, gw.ptr, gw.len);
            gate = 2.0 / (1.0 + @exp(-gd));
        }
    }
    const scale = inv_l * gate;
    for (out_head) |*ov| ov.* *= scale;
}

pub fn applySoftcap(logits: []f32, softcap: f32) void {
    if (!(softcap > 0.0)) return;
    for (logits) |*v| {
        v.* = softcap * std.math.tanh(v.* / softcap);
    }
}

pub const Vektor1Engine = struct {
    allocator: std.mem.Allocator,
    cfg: cfg_mod.Vektor1Config,
    weights: *const Weights,
    isa: cpu_isa.CpuIsa,
    vt: *const cpu_isa.KernelVTable,
    pool: *cpu_pool.ThreadPool,
    rope: RopeTables,
    kv: KvState,

    scratch_cap: u32 = 0,
    x: []f32 = &.{},
    x0: []f32 = &.{},
    a: []f32 = &.{},
    qkv: []f32 = &.{},
    q: []f32 = &.{},
    k: []f32 = &.{},
    v_own: []f32 = &.{},
    attn_y: []f32 = &.{},
    o: []f32 = &.{},
    h: []f32 = &.{},
    hc: []f32 = &.{},
    swiglu: []f32 = &.{},
    logits: []f32 = &.{},

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: cfg_mod.Vektor1Config,
        weights: *const Weights,
        max_seq: u32,
        requested_isa: ?cpu_isa.CpuIsa,
        num_threads: usize,
    ) !Vektor1Engine {
        try cfg.validate();
        const resolved_isa = try cpu_isa.resolveIsa(requested_isa);
        const vt = cpu_isa.vtableFor(resolved_isa);
        const pool = try cpu_pool.ThreadPool.init(allocator, num_threads);
        errdefer pool.deinit();

        var rope = try computeYarnRopeTables(allocator, &cfg, max_seq);
        errdefer rope.deinit();

        var kv = try KvState.init(allocator, &cfg, max_seq);
        errdefer kv.deinit();

        const logits = try allocator.alloc(f32, cfg.vocab);
        errdefer allocator.free(logits);

        var eng = Vektor1Engine{
            .allocator = allocator,
            .cfg = cfg,
            .weights = weights,
            .isa = resolved_isa,
            .vt = vt,
            .pool = pool,
            .rope = rope,
            .kv = kv,
            .logits = logits,
        };
        errdefer eng.freeScratch();
        try eng.ensureScratchCap(1);
        return eng;
    }

    fn freeScratch(self: *Vektor1Engine) void {
        inline for (.{
            &self.x,
            &self.x0,
            &self.a,
            &self.qkv,
            &self.q,
            &self.k,
            &self.v_own,
            &self.attn_y,
            &self.o,
            &self.h,
            &self.hc,
            &self.swiglu,
        }) |buf_ptr| {
            if (buf_ptr.*.len > 0) self.allocator.free(buf_ptr.*);
            buf_ptr.* = &.{};
        }
        self.scratch_cap = 0;
    }

    pub fn deinit(self: *Vektor1Engine) void {
        self.freeScratch();
        if (self.logits.len > 0) self.allocator.free(self.logits);
        self.kv.deinit();
        self.rope.deinit();
        self.pool.deinit();
    }

    pub fn reset(self: *Vektor1Engine) void {
        self.kv.reset();
    }

    fn ensureScratchCap(self: *Vektor1Engine, seq_len: u32) !void {
        try self.kv.ensureChunkCap(&self.cfg, seq_len);
        if (seq_len <= self.scratch_cap) return;
        self.freeScratch();
        errdefer self.freeScratch();

        const s: usize = seq_len;
        const c: usize = self.cfg.width;
        const q_dim: usize = self.cfg.qDim();
        const kv_dim: usize = self.cfg.kvDim();
        const fc: usize = self.cfg.mlp_fc;
        const hid: usize = self.cfg.mlp_hidden;

        self.x = try self.allocator.alloc(f32, s * c);
        self.x0 = try self.allocator.alloc(f32, s * c);
        self.a = try self.allocator.alloc(f32, s * c);
        self.qkv = try self.allocator.alloc(f32, s * (q_dim + kv_dim + kv_dim));
        self.q = try self.allocator.alloc(f32, s * q_dim);
        self.k = try self.allocator.alloc(f32, s * kv_dim);
        self.v_own = try self.allocator.alloc(f32, s * kv_dim);
        self.attn_y = try self.allocator.alloc(f32, s * q_dim);
        self.o = try self.allocator.alloc(f32, s * c);
        self.h = try self.allocator.alloc(f32, s * fc);
        self.hc = try self.allocator.alloc(f32, s * fc);
        self.swiglu = try self.allocator.alloc(f32, s * hid);
        self.scratch_cap = seq_len;
    }

    fn parallelGemmF32F16w(
        self: *Vektor1Engine,
        x_buf: []const f32,
        w_buf: []const u16,
        bias: ?[]const f32,
        out_buf: []f32,
        m: usize,
        n_rows: usize,
        k_cols: usize,
    ) void {
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            x: [*]const f32,
            w: [*]const u16,
            bias: ?[*]const f32,
            out: [*]f32,
            m: usize,
            k: usize,
            ldo: usize,
        };
        const work = struct {
            fn run(ctx: Ctx, start: usize, end: usize) void {
                ctx.vt.gemm_f32_f16w_row_range(ctx.x, ctx.w, ctx.bias, ctx.out, ctx.m, ctx.k, ctx.k, ctx.ldo, start, end);
            }
        }.run;
        self.pool.parallelForStatic(n_rows, Ctx{
            .vt = self.vt,
            .x = x_buf.ptr,
            .w = w_buf.ptr,
            .bias = if (bias) |b| b.ptr else null,
            .out = out_buf.ptr,
            .m = m,
            .k = k_cols,
            .ldo = n_rows,
        }, work);
    }

    fn parallelLayerNorm(
        self: *Vektor1Engine,
        x_buf: []const f32,
        w_buf: []const f32,
        b_buf: []const f32,
        out_buf: []f32,
        s_len: usize,
        width: usize,
    ) void {
        if (s_len <= 1) {
            if (s_len == 1) {
                self.vt.layernorm_f32_row(x_buf.ptr, w_buf.ptr, b_buf.ptr, out_buf.ptr, width, self.cfg.ln_eps);
            }
            return;
        }
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            x: [*]const f32,
            w: [*]const f32,
            b: [*]const f32,
            out: [*]f32,
            width: usize,
            eps: f32,
        };
        const work = struct {
            fn run(ctx: Ctx, start: usize, end: usize) void {
                for (start..end) |s| {
                    const off = s * ctx.width;
                    ctx.vt.layernorm_f32_row(ctx.x + off, ctx.w, ctx.b, ctx.out + off, ctx.width, ctx.eps);
                }
            }
        }.run;
        self.pool.parallelForStatic(s_len, Ctx{
            .vt = self.vt,
            .x = x_buf.ptr,
            .w = w_buf.ptr,
            .b = b_buf.ptr,
            .out = out_buf.ptr,
            .width = width,
            .eps = self.cfg.ln_eps,
        }, work);
    }

    fn parallelResidualAdd(self: *Vektor1Engine, dst: []f32, src: []const f32, n: usize) void {
        if (n < 32768) {
            self.vt.axpy_f32(dst.ptr, src.ptr, 1.0, n);
            return;
        }
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            dst: [*]f32,
            src: [*]const f32,
        };
        const work = struct {
            fn run(ctx: Ctx, start: usize, end: usize) void {
                ctx.vt.axpy_f32(ctx.dst + start, ctx.src + start, 1.0, end - start);
            }
        }.run;
        self.pool.parallelForStatic(n, Ctx{
            .vt = self.vt,
            .dst = dst.ptr,
            .src = src.ptr,
        }, work);
    }

    fn runChunk(self: *Vektor1Engine, tokens: []const u32, compute_logits: bool) !void {
        const s_u32: u32 = @intCast(tokens.len);
        const s_len: usize = tokens.len;
        const pos = self.kv.pos;
        if (pos + s_u32 > self.kv.max_seq) return error.ContextExceeded;

        try self.ensureScratchCap(s_u32);

        const c_u32 = self.cfg.width;
        const c: usize = c_u32;
        const h_u32 = self.cfg.heads;
        const kvh_u32 = self.cfg.kv_heads;
        const d_u32 = self.cfg.head_dim;
        const q_dim: usize = self.cfg.qDim();
        const kv_dim: usize = self.cfg.kvDim();
        const fc: usize = self.cfg.mlp_fc;
        const hid: usize = self.cfg.mlp_hidden;
        const L: usize = self.cfg.layers;
        const K_skips: u32 = self.cfg.unetSkips();
        const gd: usize = self.cfg.gateDims();
        const n_sc: usize = s_len * c;

        // 1. Embedding lookup: x[s, c] = x0[s, c] = (f32)wte[toks[s], c]
        for (tokens, 0..) |tid, si| {
            if (tid >= self.cfg.vocab) return error.InvalidTokenId;
            const src = self.weights.wte[@as(usize, tid) * c ..][0..c];
            const dst_off = si * c;
            for (0..c) |ci| {
                const fv = util.common.f16BitsToF32(src[ci]);
                self.x[dst_off + ci] = fv;
                self.x0[dst_off + ci] = fv;
            }
        }

        const qk_scale: f32 = self.cfg.attn_scale * @sqrt(@as(f32, @floatFromInt(d_u32)));
        const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_u32)));

        for (0..L) |li| {
            const e: u32 = @intCast(li);
            const lw = &self.weights.layers[li];
            const lk = &self.kv.layers[li];

            // 2. U-Net boundary snapshot + X0 residual mix
            if (self.cfg.has_x0_mix or self.cfg.has_unet) {
                const a_val: f32 = if (self.cfg.has_x0_mix) self.weights.res_scalars[li] else 1.0;
                const b_val: f32 = if (self.cfg.has_x0_mix) self.weights.res_scalars[L + li] else 0.0;
                const u_idx = self.cfg.unetInto(e);
                const g_val: f32 = if (u_idx) |uk| self.weights.res_scalars[2 * L + uk] else 0.0;
                const do_save: bool = self.cfg.has_unet and (e <= K_skips);
                const save_buf: ?[]f32 = if (do_save) self.kv.unet_bounds[e][0..n_sc] else null;
                const skip_buf: ?[]const f32 = if (u_idx) |uk| self.kv.unet_bounds[uk + 1][0..n_sc] else null;

                const MixCtx = struct {
                    x: []f32,
                    x0: []const f32,
                    save: ?[]f32,
                    skip: ?[]const f32,
                    a: f32,
                    b: f32,
                    g: f32,
                };
                const mixWork = struct {
                    fn run(ctx: MixCtx, start: usize, end: usize) void {
                        for (start..end) |idx| {
                            const cur = ctx.x[idx];
                            if (ctx.save) |sv| sv[idx] = cur;
                            var res = ctx.a * cur + ctx.b * ctx.x0[idx];
                            if (ctx.skip) |sk| res += ctx.g * sk[idx];
                            ctx.x[idx] = res;
                        }
                    }
                }.run;
                const mix_ctx = MixCtx{
                    .x = self.x[0..n_sc],
                    .x0 = self.x0[0..n_sc],
                    .save = save_buf,
                    .skip = skip_buf,
                    .a = a_val,
                    .b = b_val,
                    .g = g_val,
                };
                if (n_sc >= 32768) {
                    self.pool.parallelForStatic(n_sc, mix_ctx, mixWork);
                } else {
                    mixWork(mix_ctx, 0, n_sc);
                }
            }

            // 3. ln1
            self.parallelLayerNorm(self.x[0..n_sc], lw.ln1_w, lw.ln1_b, self.a[0..n_sc], s_len, c);

            // 4. QKV projection + Canon4(Q, K, V) + bias
            const v_rows: usize = self.cfg.vRows(e);
            const qkv_rows: usize = q_dim + kv_dim + v_rows;
            self.parallelGemmF32F16w(self.a[0..n_sc], lw.qkv_w, null, self.qkv[0 .. s_len * qkv_rows], s_len, qkv_rows, c);

            applyQkvCanon4Bias(
                self.pool,
                self.qkv[0 .. s_len * qkv_rows],
                lw.qkv_b,
                lw.canon_q,
                lk.canon_q,
                self.q[0 .. s_len * q_dim],
                self.cfg.canon[0],
                q_dim,
                lw.canon_k,
                lk.canon_k,
                self.k[0 .. s_len * kv_dim],
                self.cfg.canon[1],
                kv_dim,
                lw.canon_v,
                lk.canon_v,
                self.v_own[0 .. s_len * v_rows],
                self.cfg.canon[2],
                v_rows,
                s_len,
            );

            // 5. QK-Norm + YaRN RoPE + SkipV1 + FP16 KV cache write
            {
                const QkPostCtx = struct {
                    vt: *const cpu_isa.KernelVTable,
                    q: []f32,
                    k: []f32,
                    v_own: []const f32,
                    v1_buf: []f32,
                    rope: *const RopeTables,
                    lk: *LayerKv,
                    pos: u32,
                    layer_idx: u32,
                    heads: u32,
                    kv_heads: u32,
                    head_dim: u32,
                    q_dim: usize,
                    kv_dim: usize,
                    v_rows: usize,
                    has_skipv1: bool,
                    qk_scale: f32,
                    qk_eps: f32,
                };
                const qkPostWork = struct {
                    fn run(ctx: QkPostCtx, start: usize, end: usize) void {
                        const d: usize = ctx.head_dim;
                        const hf: usize = ctx.rope.hf;
                        const per_tok: usize = @as(usize, ctx.heads) + @as(usize, ctx.kv_heads);
                        for (start..end) |item| {
                            const si = item / per_tok;
                            const local = item % per_tok;
                            const abs_p = ctx.pos + @as(u32, @intCast(si));
                            const cos_row = ctx.rope.cos[@as(usize, abs_p) * hf ..][0..hf];
                            const sin_row = ctx.rope.sin[@as(usize, abs_p) * hf ..][0..hf];

                            if (local < ctx.heads) {
                                const hi = local;
                                const q_slice = ctx.q[si * ctx.q_dim + hi * d ..][0..d];
                                applyQkNormHead(ctx.vt, q_slice, ctx.qk_scale, ctx.qk_eps);
                                applyYarnRopeHead(q_slice, cos_row, sin_row);
                                continue;
                            }

                            const khi = local - ctx.heads;
                            const slot: usize = if (ctx.lk.window == 0) abs_p else (abs_p % ctx.lk.cap_slots);
                            if (khi == 0) ctx.lk.kpos[slot] = @intCast(abs_p);

                            const k_slice = ctx.k[si * ctx.kv_dim + khi * d ..][0..d];
                            applyQkNormHead(ctx.vt, k_slice, 1.0, ctx.qk_eps);
                            applyYarnRopeHead(k_slice, cos_row, sin_row);

                            const kv_dst = (khi * ctx.lk.cap_slots + slot) * d;
                            const k_dst = ctx.lk.k_cache[kv_dst..][0..d];
                            const v_dst = ctx.lk.v_cache[kv_dst..][0..d];

                            for (0..d) |di| {
                                k_dst[di] = @bitCast(@as(f16, @floatCast(k_slice[di])));
                            }

                            if (!ctx.has_skipv1) {
                                const vo = ctx.v_own[si * ctx.v_rows + khi * d ..][0..d];
                                for (0..d) |di| {
                                    v_dst[di] = @bitCast(@as(f16, @floatCast(vo[di])));
                                }
                            } else if (ctx.layer_idx == 0) {
                                const vo = ctx.v_own[si * ctx.kv_dim + khi * d ..][0..d];
                                const v1s = ctx.v1_buf[si * ctx.kv_dim + khi * d ..][0..d];
                                for (0..d) |di| {
                                    const vv = vo[di];
                                    v1s[di] = vv;
                                    v_dst[di] = @bitCast(@as(f16, @floatCast(vv)));
                                }
                            } else {
                                const v1s = ctx.v1_buf[si * ctx.kv_dim + khi * d ..][0..d];
                                const col_base = khi * d;
                                if (col_base < ctx.v_rows) {
                                    const vo = ctx.v_own[si * ctx.v_rows + col_base ..][0..d];
                                    for (0..d) |di| {
                                        const vv = 0.5 * vo[di] + 0.5 * v1s[di];
                                        v_dst[di] = @bitCast(@as(f16, @floatCast(vv)));
                                    }
                                } else {
                                    for (0..d) |di| {
                                        v_dst[di] = @bitCast(@as(f16, @floatCast(v1s[di])));
                                    }
                                }
                            }
                        }
                    }
                }.run;
                const total_qk = s_len * (@as(usize, h_u32) + @as(usize, kvh_u32));
                const qk_ctx = QkPostCtx{
                    .vt = self.vt,
                    .q = self.q[0 .. s_len * q_dim],
                    .k = self.k[0 .. s_len * kv_dim],
                    .v_own = self.v_own[0 .. s_len * v_rows],
                    .v1_buf = self.kv.v1_buf[0 .. s_len * kv_dim],
                    .rope = &self.rope,
                    .lk = lk,
                    .pos = pos,
                    .layer_idx = e,
                    .heads = h_u32,
                    .kv_heads = kvh_u32,
                    .head_dim = d_u32,
                    .q_dim = q_dim,
                    .kv_dim = kv_dim,
                    .v_rows = v_rows,
                    .has_skipv1 = self.cfg.has_skipv1,
                    .qk_scale = qk_scale,
                    .qk_eps = self.cfg.qk_norm_eps,
                };
                if (total_qk >= 8) {
                    self.pool.parallelForStatic(total_qk, qk_ctx, qkPostWork);
                } else {
                    qkPostWork(qk_ctx, 0, total_qk);
                }
            }

            // 6. GQA + Causal/SWA Attention + AttnGate
            {
                const next_pos = pos + s_u32;
                const active_slots: u32 = if (lk.window == 0) next_pos else @min(next_pos, lk.cap_slots);
                const AttnCtx = struct {
                    vt: *const cpu_isa.KernelVTable,
                    q: []const f32,
                    a: []const f32,
                    gate_w: []const f32,
                    lk: *const LayerKv,
                    attn_y: []f32,
                    pos: u32,
                    heads: u32,
                    kv_heads: u32,
                    head_dim: u32,
                    width: usize,
                    q_dim: usize,
                    gate_dims: usize,
                    has_attn_gate: bool,
                    active_slots: u32,
                    inv_sqrt_d: f32,
                };
                const attnWork = struct {
                    fn run(ctx: AttnCtx, start: usize, end: usize) void {
                        const d: usize = ctx.head_dim;
                        const head_stride = @as(usize, ctx.lk.cap_slots) * d;
                        for (start..end) |item| {
                            const si = item / ctx.heads;
                            const hi = item % ctx.heads;
                            const khi = (hi * ctx.kv_heads) / ctx.heads;
                            const qi = ctx.pos + @as(u32, @intCast(si));
                            const q_head = ctx.q[si * ctx.q_dim + hi * d ..][0..d];
                            const k_head = ctx.lk.k_cache[khi * head_stride ..][0..head_stride];
                            const v_head = ctx.lk.v_cache[khi * head_stride ..][0..head_stride];
                            const out_head = ctx.attn_y[si * ctx.q_dim + hi * d ..][0..d];
                            const ln1_row: ?[]const f32 = if (ctx.has_attn_gate) ctx.a[si * ctx.width ..][0..ctx.gate_dims] else null;
                            const gw_head: ?[]const f32 = if (ctx.has_attn_gate) ctx.gate_w[hi * ctx.gate_dims ..][0..ctx.gate_dims] else null;
                            runAttentionHead(
                                ctx.vt,
                                q_head,
                                k_head,
                                v_head,
                                ctx.lk.kpos,
                                ln1_row,
                                gw_head,
                                out_head,
                                qi,
                                ctx.active_slots,
                                ctx.lk.window,
                                ctx.head_dim,
                                ctx.inv_sqrt_d,
                            );
                        }
                    }
                }.run;
                self.pool.parallelFor(s_len * h_u32, 1, AttnCtx{
                    .vt = self.vt,
                    .q = self.q[0 .. s_len * q_dim],
                    .a = self.a[0..n_sc],
                    .gate_w = lw.attn_gate_w,
                    .lk = lk,
                    .attn_y = self.attn_y[0 .. s_len * q_dim],
                    .pos = pos,
                    .heads = h_u32,
                    .kv_heads = kvh_u32,
                    .head_dim = d_u32,
                    .width = c,
                    .q_dim = q_dim,
                    .gate_dims = gd,
                    .has_attn_gate = self.cfg.has_attn_gate,
                    .active_slots = active_slots,
                    .inv_sqrt_d = inv_sqrt_d,
                }, attnWork);
            }

            // 7. attn_out GEMM + Canon4(o) + attn_out.b + residual add
            self.parallelGemmF32F16w(self.attn_y[0 .. s_len * q_dim], lw.attn_out_w, null, self.o[0..n_sc], s_len, c, q_dim);
            applyCanon4BiasAddResidual(
                self.pool,
                self.o[0..n_sc],
                lw.canon_o,
                lw.attn_out_b,
                lk.canon_o,
                self.x[0..n_sc],
                s_len,
                c,
                self.cfg.canon[3],
            );

            // 8. ln2 + fc GEMM + Canon4(m) + fc.b + SwiGLU + proj GEMM + residual add
            self.parallelLayerNorm(self.x[0..n_sc], lw.ln2_w, lw.ln2_b, self.a[0..n_sc], s_len, c);
            self.parallelGemmF32F16w(self.a[0..n_sc], lw.fc_w, null, self.h[0 .. s_len * fc], s_len, fc, c);

            const mlp_in = if (self.cfg.has_swiglu) blk: {
                applyCanon4BiasSwiglu(
                    self.pool,
                    self.vt,
                    self.h[0 .. s_len * fc],
                    lw.canon_m,
                    lw.fc_b,
                    lk.canon_m,
                    self.swiglu[0 .. s_len * hid],
                    s_len,
                    hid,
                    self.cfg.canon[4],
                );
                break :blk self.swiglu[0 .. s_len * hid];
            } else blk: {
                applyCanon4Bias(
                    self.pool,
                    self.h[0 .. s_len * fc],
                    lw.canon_m,
                    lw.fc_b,
                    lk.canon_m,
                    self.hc[0 .. s_len * fc],
                    s_len,
                    fc,
                    0,
                    fc,
                    0,
                    fc,
                    0,
                    self.cfg.canon[4],
                );
                break :blk self.hc[0 .. s_len * hid];
            };

            self.parallelGemmF32F16w(mlp_in, lw.proj_w, null, self.o[0..n_sc], s_len, c, hid);
            self.parallelResidualAdd(self.x[0..n_sc], self.o[0..n_sc], n_sc);
        }

        self.kv.pos = pos + s_u32;
        if (!compute_logits) return;

        // 9. Final LayerNorm + tied LM head + softcap on last token row
        const last_off = (s_len - 1) * c;
        self.vt.layernorm_f32_row(
            self.x[last_off..][0..c].ptr,
            self.weights.ln_f_w.ptr,
            self.weights.ln_f_b.ptr,
            self.a[0..c].ptr,
            c,
            self.cfg.ln_eps,
        );

        const LmCtx = struct {
            vt: *const cpu_isa.KernelVTable,
            z_last: [*]const f32,
            wte: [*]const u16,
            logits: []f32,
            width: usize,
            vocab: usize,
            softcap: f32,
        };
        const lmWork = struct {
            fn run(ctx: LmCtx, start: usize, end: usize) void {
                ctx.vt.gemm_f32_f16w_row_range(ctx.z_last, ctx.wte, null, ctx.logits.ptr, 1, ctx.width, ctx.width, ctx.vocab, start, end);
                applySoftcap(ctx.logits[start..end], ctx.softcap);
            }
        }.run;
        self.pool.parallelForStatic(self.cfg.vocab, LmCtx{
            .vt = self.vt,
            .z_last = self.a[0..c].ptr,
            .wte = self.weights.wte.ptr,
            .logits = self.logits,
            .width = c,
            .vocab = self.cfg.vocab,
            .softcap = self.cfg.softcap,
        }, lmWork);
    }

    pub fn forwardPrefill(self: *Vektor1Engine, tokens: []const u32, compute_logits: bool) ![]const f32 {
        if (tokens.len == 0) return error.EmptyTokens;
        if (self.kv.pos + @as(u32, @intCast(tokens.len)) > self.kv.max_seq) return error.ContextExceeded;
        var off: usize = 0;
        while (off < tokens.len) {
            const end = @min(tokens.len, off + MAX_CHUNK_SEQ);
            try self.runChunk(tokens[off..end], compute_logits and end == tokens.len);
            off = end;
        }
        return if (compute_logits) self.logits else &.{};
    }

    pub fn forwardDecode(self: *Vektor1Engine, token: u32) ![]const f32 {
        const tok_arr = [_]u32{token};
        try self.runChunk(&tok_arr, true);
        return self.logits;
    }

    pub fn argmaxLogits(logits: []const f32) u32 {
        return util.common.argmaxF32(logits);
    }
};
