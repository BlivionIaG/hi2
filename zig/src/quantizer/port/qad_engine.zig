//! Reverse-mode autograd core for HI2 QAD.
//!
//! This module is intentionally self-contained (std only) so it can be compiled
//! and tested with plain `zig test src/quantizer/port/qad_engine.zig`.
//!
//! It provides:
//! - `Tensor`: f32/f16 storage views with explicit shape/strides/offset.
//! - `Graph`: append-only reverse-mode graph with f32 gradient buffers for all
//!   differentiable nodes, fan-out accumulation, and micro-batch accumulation on
//!   leaf gradients.
//! - Forward/backward ops required by LFM3/QAD: matmul (with transpose flags),
//!   broadcast add/mul, scalar scale, transpose (last two axes), softmax,
//!   clamped log-softmax, RMSNorm, LayerNorm, SiLU, SwiGLU (plain or clamped),
//!   gather along an axis, flat index gather, conv1d (channels-last, groups,
//!   stride, dilation, asymmetric padding), and teacher->student KL loss.
//! - `AdamW`: AdamW-style updater for row scales/LUTs with per-parameter
//!   learning rates, weight decay, optional scalar or per-element bounds,
//!   grad-norm clipping, and cosine LR scheduling.
//!
//! Numerical conventions match `qad_v6.zig` where the two overlap:
//! - KL uses teacher log-probabilities: `sum(exp(t) * (t - s)) / (batch * max(seq, 1))`.
//! - Clamped log-softmax clamps the forward log-probability at `clamp_min` and
//!   zeroes the gradient of clamped entries before the softmax Jacobian.
//! - Clamped SwiGLU clamps gate at `+limit` and up to `[-limit, +limit]` with
//!   the same boundary masks as `qad_v6.clampedSwiGluBwd` / `Fwd`.
//! - AdamW stores raw first/second moments and applies the same bias correction
//!   and decoupled weight decay as `qad_v6.AdamW`.
//!
//! Gradient layout: every node's gradient buffer is contiguous row-major in the
//! logical shape of its forward tensor, independent of the forward tensor's
//! strides (leaf inputs may be non-contiguous views).

const std = @import("std");

pub const max_rank: usize = 8;
pub const max_parents: usize = 4;

// ---------------------------------------------------------------------------
// Tensor: f32/f16 storage views with shape/strides
// ---------------------------------------------------------------------------

pub const DType = enum { f32, f16 };

pub const Storage = union(enum) {
    f32: []const f32,
    f16: []const f16,
};

pub const Tensor = struct {
    storage: Storage,
    shape: []const usize,
    strides: []const isize,
    offset: usize = 0,

    pub fn dtype(self: *const Tensor) DType {
        return switch (self.storage) {
            .f32 => .f32,
            .f16 => .f16,
        };
    }

    pub fn rank(self: *const Tensor) usize {
        return self.shape.len;
    }

    pub fn numel(self: *const Tensor) usize {
        var n: usize = 1;
        for (self.shape) |dim| n *= dim;
        return n;
    }

    pub fn isContiguous(self: *const Tensor) bool {
        var expected: isize = 1;
        var i = self.shape.len;
        while (i > 0) {
            i -= 1;
            const dim = self.shape[i];
            if (dim > 1 and self.strides[i] != expected) return false;
            expected = std.math.mul(isize, expected, std.math.cast(isize, dim) orelse return false) catch return false;
        }
        return true;
    }

    pub fn physicalIndex(self: *const Tensor, coords: []const usize) usize {
        std.debug.assert(coords.len == self.shape.len);
        var p: isize = @intCast(self.offset);
        for (0..self.shape.len) |i| {
            p += @as(isize, @intCast(coords[i])) * self.strides[i];
        }
        return @intCast(p);
    }

    pub fn readAt(self: *const Tensor, coords: []const usize) f32 {
        return readStorage(self.storage, self.physicalIndex(coords));
    }

    /// Read element at row-major logical linear index, honoring storage strides.
    pub fn readLogical(self: *const Tensor, linear: usize) f32 {
        if (self.isContiguous()) {
            return readStorage(self.storage, self.offset + linear);
        }
        var rem = linear;
        var p: isize = @intCast(self.offset);
        var i = self.shape.len;
        while (i > 0) {
            i -= 1;
            const dim = self.shape[i];
            if (dim == 0) return 0.0;
            const coord = rem % dim;
            rem /= dim;
            p += @as(isize, @intCast(coord)) * self.strides[i];
        }
        return readStorage(self.storage, @intCast(p));
    }

    pub fn validate(self: *const Tensor) !void {
        if (self.shape.len != self.strides.len) return error.InvalidTensorView;
        if (self.shape.len > max_rank) return error.UnsupportedRank;
        const storage_len: usize = switch (self.storage) {
            .f32 => |s| s.len,
            .f16 => |s| s.len,
        };
        const total = try checkedNumel(self.shape);
        if (total == 0) {
            if (self.offset > storage_len) return error.InvalidTensorView;
            return;
        }
        if (self.offset >= storage_len) return error.InvalidTensorView;
        var min_idx: isize = std.math.cast(isize, self.offset) orelse return error.InvalidTensorView;
        var max_idx: isize = min_idx;
        for (self.shape, self.strides) |dim, stride| {
            if (dim == 0) continue;
            const span = std.math.cast(isize, dim - 1) orelse return error.InvalidTensorView;
            const delta = std.math.mul(isize, span, stride) catch return error.InvalidTensorView;
            if (delta >= 0) max_idx += delta else min_idx += delta;
        }
        if (min_idx < 0) return error.InvalidTensorView;
        const max_u = std.math.cast(usize, max_idx) orelse return error.InvalidTensorView;
        if (max_u >= storage_len) return error.InvalidTensorView;
    }

    /// Returns a contiguous f32 slice when this view is f32 and contiguous,
    /// otherwise null.
    pub fn contiguousF32(self: *const Tensor) ?[]const f32 {
        if (!self.isContiguous()) return null;
        return switch (self.storage) {
            .f32 => |s| blk: {
                const n = self.numel();
                if (self.offset > s.len or n > s.len - self.offset) break :blk null;
                break :blk s[self.offset .. self.offset + n];
            },
            .f16 => null,
        };
    }

    pub fn copyToF32(self: *const Tensor, out: []f32) !void {
        const n = self.numel();
        if (out.len != n) return error.InvalidShape;
        for (0..n) |i| out[i] = self.readLogical(i);
    }
};

fn readStorage(storage: Storage, index: usize) f32 {
    return switch (storage) {
        .f32 => |s| s[index],
        .f16 => |s| @floatCast(s[index]),
    };
}

fn checkedNumel(shape: []const usize) !usize {
    var n: usize = 1;
    for (shape) |dim| n = std.math.mul(usize, n, dim) catch return error.ShapeOverflow;
    return n;
}

fn fillContiguousStrides(shape: []const usize, strides: []isize) !void {
    var stride: usize = 1;
    var i = shape.len;
    while (i > 0) {
        i -= 1;
        if (stride > @as(usize, std.math.maxInt(isize))) return error.ShapeOverflow;
        strides[i] = @intCast(stride);
        stride = std.math.mul(usize, stride, shape[i]) catch return error.ShapeOverflow;
    }
}

fn shapesEqual(a: []const usize, b: []const usize) bool {
    if (a.len != b.len) return false;
    for (a, b) |av, bv| {
        if (av != bv) return false;
    }
    return true;
}

fn productRange(shape: []const usize, start: usize, end: usize) !usize {
    var p: usize = 1;
    for (shape[start..end]) |d| p = std.math.mul(usize, p, d) catch return error.ShapeOverflow;
    return p;
}

fn decodeLinear(linear: usize, shape: []const usize, coords: *[max_rank]usize) void {
    var rem = linear;
    var i = shape.len;
    while (i > 0) {
        i -= 1;
        const dim = shape[i];
        if (dim == 0) {
            coords[i] = 0;
        } else {
            coords[i] = rem % dim;
            rem /= dim;
        }
    }
}

fn encodeLinear(coords: []const usize, shape: []const usize) usize {
    var lin: usize = 0;
    for (shape, 0..) |dim, i| lin = lin * dim + coords[i];
    return lin;
}

fn computeBroadcastShape(a: []const usize, b: []const usize, out: []usize) !usize {
    if (a.len > max_rank or b.len > max_rank) return error.UnsupportedRank;
    const rank = @max(a.len, b.len);
    if (rank > out.len) return error.UnsupportedRank;
    for (0..rank) |i| {
        const da: usize = if (i + a.len >= rank) a[i + a.len - rank] else 1;
        const db: usize = if (i + b.len >= rank) b[i + b.len - rank] else 1;
        if (da != db and da != 1 and db != 1) return error.ShapeMismatch;
        out[i] = @max(da, db);
    }
    return rank;
}

fn broadcastLinear(child_shape: []const usize, out_coords: []const usize) usize {
    const out_rank = out_coords.len;
    const offset = out_rank - child_shape.len;
    var lin: usize = 0;
    for (child_shape, 0..) |dim, k| {
        var coord = out_coords[offset + k];
        if (dim == 1) coord = 0;
        lin = lin * dim + coord;
    }
    return lin;
}

// ---------------------------------------------------------------------------
// Graph nodes
// ---------------------------------------------------------------------------

pub const NodeId = usize;

pub const MatmulOptions = struct {
    transpose_a: bool = false,
    transpose_b: bool = false,
};

pub const SwiGluOptions = struct {
    /// When set, matches `qad_v6` `ClampedSwiGLU(limit)`:
    /// `silu(min(gate, limit)) * clamp(up, -limit, limit)`.
    clamp_limit: ?f32 = null,
};

pub const RmsNormOptions = struct {
    weight: ?NodeId = null,
    eps: f32 = 1e-5,
};

pub const LayerNormOptions = struct {
    weight: ?NodeId = null,
    bias: ?NodeId = null,
    eps: f32 = 1e-5,
};

pub const Conv1dOptions = struct {
    stride: usize = 1,
    dilation: usize = 1,
    pad_left: usize = 0,
    pad_right: usize = 0,
    groups: usize = 1,
};

const MatmulCtx = struct {
    m: usize,
    k: usize,
    n: usize,
    transpose_a: bool,
    transpose_b: bool,
};

const ScaleCtx = struct { factor: f32 };

const SoftmaxCtx = struct { axis: usize };

const LogSoftmaxCtx = struct { clamp_min: f32 };

const NormCtx = struct {
    eps: f32,
    weight_parent: ?u8 = null,
    bias_parent: ?u8 = null,
};

const SwiGluCtx = struct { clamp_limit: ?f32 };

const GatherAxisCtx = struct {
    axis: usize,
    indices: []const u32,
};

const GatherFlatCtx = struct {
    indices: []const u32,
};

const Conv1dCtx = struct {
    stride: usize,
    dilation: usize,
    pad_left: usize,
    pad_right: usize,
    groups: usize,
    batch: usize,
    in_len: usize,
    c_in: usize,
    out_len: usize,
    c_out: usize,
    kernel: usize,
    c_in_per_group: usize,
    batched: bool,
};

const KlCtx = struct { denom: f64 };

const NodeOp = union(enum) {
    leaf,
    matmul: MatmulCtx,
    add,
    mul,
    scale: ScaleCtx,
    transpose,
    softmax: SoftmaxCtx,
    log_softmax: LogSoftmaxCtx,
    rms_norm: NormCtx,
    layer_norm: NormCtx,
    silu,
    swiglu: SwiGluCtx,
    gather_axis: GatherAxisCtx,
    gather_flat: GatherFlatCtx,
    conv1d: Conv1dCtx,
    kl_div: KlCtx,
};

const Node = struct {
    tensor: Tensor,
    op: NodeOp,
    parents: [max_parents]NodeId = @splat(0),
    num_parents: u8 = 0,
    requires_grad: bool = false,
    active: bool = false,
    grad: ?[]f32 = null,
};

const TensorBuffer = struct {
    tensor: Tensor,
    data: []f32,
};

pub const Graph = struct {
    arena: std.heap.ArenaAllocator,
    nodes: std.ArrayList(Node),

    pub fn init(allocator: std.mem.Allocator) Graph {
        return .{
            .arena = std.heap.ArenaAllocator.init(allocator),
            .nodes = std.ArrayList(Node).empty,
        };
    }

    pub fn deinit(self: *Graph) void {
        self.arena.deinit();
        self.* = undefined;
    }

    fn alloc(self: *Graph) std.mem.Allocator {
        return self.arena.allocator();
    }

    pub fn nodeCount(self: *const Graph) usize {
        return self.nodes.items.len;
    }

    fn checkNode(self: *const Graph, id: NodeId) !void {
        if (id >= self.nodes.items.len) return error.InvalidNode;
    }

    fn addNode(self: *Graph, tensor: Tensor, requires_grad: bool, op: NodeOp, parents: []const NodeId) !NodeId {
        if (parents.len > max_parents) return error.TooManyInputs;
        var node = Node{
            .tensor = tensor,
            .op = op,
            .requires_grad = requires_grad,
        };
        for (parents, 0..) |p, i| {
            if (p >= self.nodes.items.len) return error.InvalidNode;
            node.parents[i] = p;
        }
        node.num_parents = @intCast(parents.len);
        const id = self.nodes.items.len;
        try self.nodes.append(self.alloc(), node);
        return id;
    }

    pub fn addLeafTensor(self: *Graph, tensor: Tensor, requires_grad: bool) !NodeId {
        try tensor.validate();
        const a = self.alloc();
        const shape = try a.dupe(usize, tensor.shape);
        const strides = try a.dupe(isize, tensor.strides);
        const t = Tensor{
            .storage = tensor.storage,
            .shape = shape,
            .strides = strides,
            .offset = tensor.offset,
        };
        return try self.addNode(t, requires_grad, .leaf, &.{});
    }

    pub fn leafF32(self: *Graph, data: []const f32, shape: []const usize, requires_grad: bool) !NodeId {
        if (shape.len > max_rank) return error.UnsupportedRank;
        const a = self.alloc();
        const shape_copy = try a.dupe(usize, shape);
        const strides = try a.alloc(isize, shape.len);
        try fillContiguousStrides(shape_copy, strides);
        const t = Tensor{
            .storage = .{ .f32 = data },
            .shape = shape_copy,
            .strides = strides,
            .offset = 0,
        };
        try t.validate();
        return try self.addNode(t, requires_grad, .leaf, &.{});
    }

    pub fn leafF16(self: *Graph, data: []const f16, shape: []const usize, requires_grad: bool) !NodeId {
        if (shape.len > max_rank) return error.UnsupportedRank;
        const a = self.alloc();
        const shape_copy = try a.dupe(usize, shape);
        const strides = try a.alloc(isize, shape.len);
        try fillContiguousStrides(shape_copy, strides);
        const t = Tensor{
            .storage = .{ .f16 = data },
            .shape = shape_copy,
            .strides = strides,
            .offset = 0,
        };
        try t.validate();
        return try self.addNode(t, requires_grad, .leaf, &.{});
    }

    fn allocOutputF32(self: *Graph, shape: []const usize) !TensorBuffer {
        if (shape.len > max_rank) return error.UnsupportedRank;
        const a = self.alloc();
        const shape_copy = try a.dupe(usize, shape);
        const strides = try a.alloc(isize, shape.len);
        try fillContiguousStrides(shape_copy, strides);
        const n = try checkedNumel(shape_copy);
        const data = try a.alloc(f32, n);
        @memset(data, 0.0);
        const tensor = Tensor{
            .storage = .{ .f32 = data },
            .shape = shape_copy,
            .strides = strides,
            .offset = 0,
        };
        return .{ .tensor = tensor, .data = data };
    }

    pub fn outputTensor(self: *const Graph, id: NodeId) Tensor {
        return self.nodes.items[id].tensor;
    }

    pub fn outputF32(self: *const Graph, id: NodeId) ![]const f32 {
        try self.checkNode(id);
        return self.nodes.items[id].tensor.contiguousF32() orelse error.NotContiguousF32;
    }

    pub fn scalarValue(self: *const Graph, id: NodeId) !f32 {
        try self.checkNode(id);
        const t = self.nodes.items[id].tensor;
        if (t.numel() != 1) return error.NotScalar;
        return t.readLogical(0);
    }

    pub fn gradSlice(self: *const Graph, id: NodeId) ?[]const f32 {
        if (id >= self.nodes.items.len) return null;
        if (self.nodes.items[id].grad) |g| return g;
        return null;
    }

    pub fn accumulateGradInto(self: *const Graph, id: NodeId, dst: []f32) !void {
        try self.checkNode(id);
        const g = self.nodes.items[id].grad orelse return error.GradUnavailable;
        if (dst.len != g.len) return error.InvalidGradShape;
        for (dst, g) |*d, gv| d.* += gv;
    }

    pub fn zeroGrad(self: *Graph) void {
        for (self.nodes.items) |*node| {
            node.active = false;
            if (node.grad) |g| @memset(g, 0.0);
        }
    }

    fn ensureGrad(self: *Graph, id: NodeId) ![]f32 {
        const node = &self.nodes.items[id];
        if (node.grad) |g| return g;
        const n = node.tensor.numel();
        const g = try self.alloc().alloc(f32, n);
        @memset(g, 0.0);
        node.grad = g;
        return g;
    }

    fn parentGrad(self: *Graph, id: NodeId) !?[]f32 {
        if (!self.nodes.items[id].requires_grad) return null;
        const g = try self.ensureGrad(id);
        self.nodes.items[id].active = true;
        return g;
    }

    fn resetForBackward(self: *Graph) void {
        for (self.nodes.items) |*node| {
            node.active = false;
            if (node.requires_grad and node.op != .leaf) {
                if (node.grad) |g| @memset(g, 0.0);
            }
        }
    }

    /// Reverse-mode pass from a scalar loss with seed gradient 1.
    /// Intermediate gradients are recomputed each pass; leaf gradients
    /// accumulate across passes until `zeroGrad()` is called.
    pub fn backward(self: *Graph, loss_id: NodeId) !void {
        try self.checkNode(loss_id);
        if (!self.nodes.items[loss_id].requires_grad) return error.NoGradient;
        if (self.nodes.items[loss_id].tensor.numel() != 1) return error.LossNotScalar;
        self.resetForBackward();
        const g = try self.ensureGrad(loss_id);
        g[0] += 1.0;
        self.nodes.items[loss_id].active = true;
        try self.propagate();
    }

    /// Reverse-mode pass with an explicit upstream gradient for `node_id`.
    /// Useful for Jacobian-vector products and non-scalar graph roots.
    pub fn backwardWithGrad(self: *Graph, node_id: NodeId, seed: []const f32) !void {
        try self.checkNode(node_id);
        if (!self.nodes.items[node_id].requires_grad) return error.NoGradient;
        if (seed.len != self.nodes.items[node_id].tensor.numel()) return error.InvalidGradShape;
        self.resetForBackward();
        const g = try self.ensureGrad(node_id);
        for (g, seed) |*dst, sv| dst.* += sv;
        self.nodes.items[node_id].active = true;
        try self.propagate();
    }

    fn propagate(self: *Graph) !void {
        var i = self.nodes.items.len;
        while (i > 0) {
            i -= 1;
            if (!self.nodes.items[i].requires_grad or !self.nodes.items[i].active) continue;
            const g = self.nodes.items[i].grad orelse continue;
            switch (self.nodes.items[i].op) {
                .leaf => {},
                .matmul => |ctx| try self.backwardMatmul(i, g, ctx),
                .add => try self.backwardAdd(i, g),
                .mul => try self.backwardMul(i, g),
                .scale => |ctx| try self.backwardScaleOp(i, g, ctx),
                .transpose => try self.backwardTranspose(i, g),
                .softmax => |ctx| try self.backwardSoftmax(i, g, ctx),
                .log_softmax => |ctx| try self.backwardLogSoftmax(i, g, ctx),
                .rms_norm => |ctx| try self.backwardRmsNorm(i, g, ctx),
                .layer_norm => |ctx| try self.backwardLayerNorm(i, g, ctx),
                .silu => try self.backwardSilu(i, g),
                .swiglu => |ctx| try self.backwardSwiGlu(i, g, ctx),
                .gather_axis => |ctx| try self.backwardGatherAxis(i, g, ctx),
                .gather_flat => |ctx| try self.backwardGatherFlat(i, g, ctx),
                .conv1d => |ctx| try self.backwardConv1d(i, g, ctx),
                .kl_div => |ctx| try self.backwardKlDiv(i, g, ctx),
            }
        }
    }

    // -----------------------------------------------------------------------
    // matmul
    // -----------------------------------------------------------------------

    fn matmulAIndex(ctx: MatmulCtx, i: usize, p: usize) usize {
        return if (ctx.transpose_a) p * ctx.m + i else i * ctx.k + p;
    }

    fn matmulBIndex(ctx: MatmulCtx, p: usize, j: usize) usize {
        return if (ctx.transpose_b) j * ctx.k + p else p * ctx.n + j;
    }

    pub fn matmul(self: *Graph, a: NodeId, b: NodeId, options: MatmulOptions) !NodeId {
        try self.checkNode(a);
        try self.checkNode(b);
        const a_t = self.nodes.items[a].tensor;
        const b_t = self.nodes.items[b].tensor;
        if (a_t.shape.len != 2 or b_t.shape.len != 2) return error.InvalidRank;
        const m = if (options.transpose_a) a_t.shape[1] else a_t.shape[0];
        const k = if (options.transpose_a) a_t.shape[0] else a_t.shape[1];
        const kb = if (options.transpose_b) b_t.shape[1] else b_t.shape[0];
        const n = if (options.transpose_b) b_t.shape[0] else b_t.shape[1];
        if (k != kb) return error.ShapeMismatch;
        const out_shape = [_]usize{ m, n };
        const out = try self.allocOutputF32(&out_shape);
        const ctx = MatmulCtx{
            .m = m,
            .k = k,
            .n = n,
            .transpose_a = options.transpose_a,
            .transpose_b = options.transpose_b,
        };
        for (0..m) |i| {
            for (0..n) |j| {
                var acc: f32 = 0.0;
                for (0..k) |p| {
                    const av = a_t.readLogical(matmulAIndex(ctx, i, p));
                    const bv = b_t.readLogical(matmulBIndex(ctx, p, j));
                    acc += av * bv;
                }
                out.data[i * n + j] = acc;
            }
        }
        const rg = self.nodes.items[a].requires_grad or self.nodes.items[b].requires_grad;
        return try self.addNode(out.tensor, rg, .{ .matmul = ctx }, &[_]NodeId{ a, b });
    }

    fn backwardMatmul(self: *Graph, id: NodeId, g: []const f32, ctx: MatmulCtx) !void {
        const a = self.nodes.items[id].parents[0];
        const b = self.nodes.items[id].parents[1];
        const ga = try self.parentGrad(a);
        const gb = try self.parentGrad(b);
        if (ga == null and gb == null) return;
        const a_t = self.nodes.items[a].tensor;
        const b_t = self.nodes.items[b].tensor;
        for (0..ctx.m) |i| {
            for (0..ctx.n) |j| {
                const gv = g[i * ctx.n + j];
                if (gv == 0.0) continue;
                for (0..ctx.k) |p| {
                    const ai = matmulAIndex(ctx, i, p);
                    const bi = matmulBIndex(ctx, p, j);
                    if (ga) |pga| pga[ai] += gv * b_t.readLogical(bi);
                    if (gb) |pgb| pgb[bi] += gv * a_t.readLogical(ai);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // add / mul with NumPy-style trailing broadcasting
    // -----------------------------------------------------------------------

    pub fn add(self: *Graph, a: NodeId, b: NodeId) !NodeId {
        try self.checkNode(a);
        try self.checkNode(b);
        const a_t = self.nodes.items[a].tensor;
        const b_t = self.nodes.items[b].tensor;
        var shape_buf: [max_rank]usize = undefined;
        const rank = try computeBroadcastShape(a_t.shape, b_t.shape, &shape_buf);
        const result_shape = shape_buf[0..rank];
        const out = try self.allocOutputF32(result_shape);
        const a_same = shapesEqual(a_t.shape, result_shape);
        const b_same = shapesEqual(b_t.shape, result_shape);
        if (a_same and b_same) {
            for (out.data, 0..) |*o, i| o.* = a_t.readLogical(i) + b_t.readLogical(i);
        } else if (a_same and b_t.numel() == 1) {
            const bv = b_t.readLogical(0);
            for (out.data, 0..) |*o, i| o.* = a_t.readLogical(i) + bv;
        } else if (b_same and a_t.numel() == 1) {
            const av = a_t.readLogical(0);
            for (out.data, 0..) |*o, i| o.* = av + b_t.readLogical(i);
        } else {
            for (out.data, 0..) |*o, i| {
                var coords: [max_rank]usize = undefined;
                decodeLinear(i, result_shape, &coords);
                const av = a_t.readLogical(broadcastLinear(a_t.shape, coords[0..rank]));
                const bv = b_t.readLogical(broadcastLinear(b_t.shape, coords[0..rank]));
                o.* = av + bv;
            }
        }
        const rg = self.nodes.items[a].requires_grad or self.nodes.items[b].requires_grad;
        return try self.addNode(out.tensor, rg, .add, &[_]NodeId{ a, b });
    }

    fn backwardAdd(self: *Graph, id: NodeId, g: []const f32) !void {
        const a = self.nodes.items[id].parents[0];
        const b = self.nodes.items[id].parents[1];
        const ga = try self.parentGrad(a);
        const gb = try self.parentGrad(b);
        if (ga == null and gb == null) return;
        const out_shape = self.nodes.items[id].tensor.shape;
        const a_shape = self.nodes.items[a].tensor.shape;
        const b_shape = self.nodes.items[b].tensor.shape;
        const a_numel = self.nodes.items[a].tensor.numel();
        const b_numel = self.nodes.items[b].tensor.numel();
        const a_same = shapesEqual(a_shape, out_shape);
        const b_same = shapesEqual(b_shape, out_shape);
        if (a_same and b_same) {
            for (g, 0..) |gv, i| {
                if (ga) |pga| pga[i] += gv;
                if (gb) |pgb| pgb[i] += gv;
            }
        } else if (a_same and b_numel == 1) {
            var b_sum: f32 = 0.0;
            for (g, 0..) |gv, i| {
                if (ga) |pga| pga[i] += gv;
                b_sum += gv;
            }
            if (gb) |pgb| pgb[0] += b_sum;
        } else if (b_same and a_numel == 1) {
            var a_sum: f32 = 0.0;
            for (g, 0..) |gv, i| {
                if (gb) |pgb| pgb[i] += gv;
                a_sum += gv;
            }
            if (ga) |pga| pga[0] += a_sum;
        } else {
            for (g, 0..) |gv, i| {
                var coords: [max_rank]usize = undefined;
                decodeLinear(i, out_shape, &coords);
                if (ga) |pga| pga[broadcastLinear(a_shape, coords[0..out_shape.len])] += gv;
                if (gb) |pgb| pgb[broadcastLinear(b_shape, coords[0..out_shape.len])] += gv;
            }
        }
    }

    pub fn mul(self: *Graph, a: NodeId, b: NodeId) !NodeId {
        try self.checkNode(a);
        try self.checkNode(b);
        const a_t = self.nodes.items[a].tensor;
        const b_t = self.nodes.items[b].tensor;
        var shape_buf: [max_rank]usize = undefined;
        const rank = try computeBroadcastShape(a_t.shape, b_t.shape, &shape_buf);
        const result_shape = shape_buf[0..rank];
        const out = try self.allocOutputF32(result_shape);
        const a_same = shapesEqual(a_t.shape, result_shape);
        const b_same = shapesEqual(b_t.shape, result_shape);
        if (a_same and b_same) {
            for (out.data, 0..) |*o, i| o.* = a_t.readLogical(i) * b_t.readLogical(i);
        } else if (a_same and b_t.numel() == 1) {
            const bv = b_t.readLogical(0);
            for (out.data, 0..) |*o, i| o.* = a_t.readLogical(i) * bv;
        } else if (b_same and a_t.numel() == 1) {
            const av = a_t.readLogical(0);
            for (out.data, 0..) |*o, i| o.* = av * b_t.readLogical(i);
        } else {
            for (out.data, 0..) |*o, i| {
                var coords: [max_rank]usize = undefined;
                decodeLinear(i, result_shape, &coords);
                const av = a_t.readLogical(broadcastLinear(a_t.shape, coords[0..rank]));
                const bv = b_t.readLogical(broadcastLinear(b_t.shape, coords[0..rank]));
                o.* = av * bv;
            }
        }
        const rg = self.nodes.items[a].requires_grad or self.nodes.items[b].requires_grad;
        return try self.addNode(out.tensor, rg, .mul, &[_]NodeId{ a, b });
    }

    fn backwardMul(self: *Graph, id: NodeId, g: []const f32) !void {
        const a = self.nodes.items[id].parents[0];
        const b = self.nodes.items[id].parents[1];
        const ga = try self.parentGrad(a);
        const gb = try self.parentGrad(b);
        if (ga == null and gb == null) return;
        const out_shape = self.nodes.items[id].tensor.shape;
        const a_t = self.nodes.items[a].tensor;
        const b_t = self.nodes.items[b].tensor;
        const a_same = shapesEqual(a_t.shape, out_shape);
        const b_same = shapesEqual(b_t.shape, out_shape);
        if (a_same and b_same) {
            for (g, 0..) |gv, i| {
                const av = a_t.readLogical(i);
                const bv = b_t.readLogical(i);
                if (ga) |pga| pga[i] += gv * bv;
                if (gb) |pgb| pgb[i] += gv * av;
            }
        } else if (a_same and b_t.numel() == 1) {
            const bv = b_t.readLogical(0);
            for (g, 0..) |gv, i| {
                if (ga) |pga| pga[i] += gv * bv;
                if (gb) |pgb| pgb[0] += gv * a_t.readLogical(i);
            }
        } else if (b_same and a_t.numel() == 1) {
            const av = a_t.readLogical(0);
            for (g, 0..) |gv, i| {
                if (ga) |pga| pga[0] += gv * b_t.readLogical(i);
                if (gb) |pgb| pgb[i] += gv * av;
            }
        } else {
            for (g, 0..) |gv, i| {
                var coords: [max_rank]usize = undefined;
                decodeLinear(i, out_shape, &coords);
                const la = broadcastLinear(a_t.shape, coords[0..out_shape.len]);
                const lb = broadcastLinear(b_t.shape, coords[0..out_shape.len]);
                if (ga) |pga| pga[la] += gv * b_t.readLogical(lb);
                if (gb) |pgb| pgb[lb] += gv * a_t.readLogical(la);
            }
        }
    }

    // -----------------------------------------------------------------------
    // scale (scalar multiply)
    // -----------------------------------------------------------------------

    pub fn scale(self: *Graph, x: NodeId, factor: f32) !NodeId {
        try self.checkNode(x);
        const x_t = self.nodes.items[x].tensor;
        const out = try self.allocOutputF32(x_t.shape);
        for (out.data, 0..) |*o, i| o.* = x_t.readLogical(i) * factor;
        const rg = self.nodes.items[x].requires_grad;
        return try self.addNode(out.tensor, rg, .{ .scale = .{ .factor = factor } }, &[_]NodeId{x});
    }

    fn backwardScaleOp(self: *Graph, id: NodeId, g: []const f32, ctx: ScaleCtx) !void {
        const x = self.nodes.items[id].parents[0];
        const gx = (try self.parentGrad(x)) orelse return;
        for (g, 0..) |gv, i| gx[i] += gv * ctx.factor;
    }

    // -----------------------------------------------------------------------
    // transpose (last two axes)
    // -----------------------------------------------------------------------

    pub fn transpose(self: *Graph, x: NodeId) !NodeId {
        try self.checkNode(x);
        const x_t = self.nodes.items[x].tensor;
        const rank = x_t.shape.len;
        if (rank < 2) return error.InvalidRank;
        var out_shape: [max_rank]usize = undefined;
        @memcpy(out_shape[0..rank], x_t.shape);
        const tmp = out_shape[rank - 2];
        out_shape[rank - 2] = out_shape[rank - 1];
        out_shape[rank - 1] = tmp;
        const out = try self.allocOutputF32(out_shape[0..rank]);
        var coords: [max_rank]usize = undefined;
        for (out.data, 0..) |*o, i| {
            decodeLinear(i, out_shape[0..rank], &coords);
            const swap = coords[rank - 2];
            coords[rank - 2] = coords[rank - 1];
            coords[rank - 1] = swap;
            const in_lin = encodeLinear(coords[0..rank], x_t.shape);
            o.* = x_t.readLogical(in_lin);
        }
        const rg = self.nodes.items[x].requires_grad;
        return try self.addNode(out.tensor, rg, .transpose, &[_]NodeId{x});
    }

    fn backwardTranspose(self: *Graph, id: NodeId, g: []const f32) !void {
        const x = self.nodes.items[id].parents[0];
        const gx = (try self.parentGrad(x)) orelse return;
        const x_shape = self.nodes.items[x].tensor.shape;
        const out_shape = self.nodes.items[id].tensor.shape;
        const rank = x_shape.len;
        const n = self.nodes.items[x].tensor.numel();
        var coords: [max_rank]usize = undefined;
        for (0..n) |lin| {
            decodeLinear(lin, x_shape, &coords);
            const swap = coords[rank - 2];
            coords[rank - 2] = coords[rank - 1];
            coords[rank - 1] = swap;
            const out_lin = encodeLinear(coords[0..rank], out_shape);
            gx[lin] += g[out_lin];
        }
    }

    // -----------------------------------------------------------------------
    // softmax / log_softmax
    // -----------------------------------------------------------------------

    pub fn softmax(self: *Graph, x: NodeId) !NodeId {
        try self.checkNode(x);
        const rank = self.nodes.items[x].tensor.shape.len;
        if (rank == 0) return error.InvalidRank;
        return self.softmaxAxis(x, rank - 1);
    }

    pub fn softmaxAxis(self: *Graph, x: NodeId, axis: usize) !NodeId {
        try self.checkNode(x);
        const x_t = self.nodes.items[x].tensor;
        const rank = x_t.shape.len;
        if (rank == 0 or axis >= rank) return error.InvalidAxis;
        const axis_dim = x_t.shape[axis];
        if (axis_dim == 0) return error.InvalidShape;
        const leading = try productRange(x_t.shape, 0, axis);
        const trailing = try productRange(x_t.shape, axis + 1, rank);
        const out = try self.allocOutputF32(x_t.shape);
        for (0..leading) |lead| {
            for (0..trailing) |t| {
                const base = lead * axis_dim * trailing + t;
                var mx: f32 = x_t.readLogical(base);
                for (1..axis_dim) |a| {
                    const v = x_t.readLogical(base + a * trailing);
                    if (v > mx) mx = v;
                }
                var sum: f64 = 0.0;
                for (0..axis_dim) |a| {
                    const v = x_t.readLogical(base + a * trailing);
                    sum += @exp(@as(f64, @floatCast(v - mx)));
                }
                const inv_sum: f64 = 1.0 / sum;
                for (0..axis_dim) |a| {
                    const v = x_t.readLogical(base + a * trailing);
                    const p = @exp(@as(f64, @floatCast(v - mx))) * inv_sum;
                    out.data[base + a * trailing] = @floatCast(p);
                }
            }
        }
        const rg = self.nodes.items[x].requires_grad;
        return try self.addNode(out.tensor, rg, .{ .softmax = .{ .axis = axis } }, &[_]NodeId{x});
    }

    fn backwardSoftmax(self: *Graph, id: NodeId, g: []const f32, ctx: SoftmaxCtx) !void {
        const x = self.nodes.items[id].parents[0];
        const gx = (try self.parentGrad(x)) orelse return;
        const y_t = self.nodes.items[id].tensor;
        const shape = y_t.shape;
        const rank = shape.len;
        const axis_dim = shape[ctx.axis];
        const leading = try productRange(shape, 0, ctx.axis);
        const trailing = try productRange(shape, ctx.axis + 1, rank);
        for (0..leading) |lead| {
            for (0..trailing) |t| {
                const base = lead * axis_dim * trailing + t;
                var dot: f64 = 0.0;
                for (0..axis_dim) |a| {
                    const idx = base + a * trailing;
                    dot += @as(f64, @floatCast(g[idx])) * @as(f64, @floatCast(y_t.readLogical(idx)));
                }
                for (0..axis_dim) |a| {
                    const idx = base + a * trailing;
                    const yv: f64 = @floatCast(y_t.readLogical(idx));
                    const gv: f64 = @floatCast(g[idx]);
                    gx[idx] += @floatCast(yv * (gv - dot));
                }
            }
        }
    }

    pub fn logSoftmax(self: *Graph, x: NodeId) !NodeId {
        return self.logSoftmaxClamped(x, -100.0);
    }

    pub fn logSoftmaxClamped(self: *Graph, x: NodeId, clamp_min: f32) !NodeId {
        try self.checkNode(x);
        const x_t = self.nodes.items[x].tensor;
        const rank = x_t.shape.len;
        if (rank == 0) return error.InvalidRank;
        const cols = x_t.shape[rank - 1];
        if (cols == 0) return error.InvalidShape;
        const rows = x_t.numel() / cols;
        const out = try self.allocOutputF32(x_t.shape);
        for (0..rows) |r| {
            const base = r * cols;
            var mx: f32 = x_t.readLogical(base);
            for (1..cols) |c| {
                const v = x_t.readLogical(base + c);
                if (v > mx) mx = v;
            }
            var sum: f64 = 0.0;
            for (0..cols) |c| {
                const v = x_t.readLogical(base + c);
                sum += @exp(@as(f64, @floatCast(v - mx)));
            }
            const lse: f32 = mx + @as(f32, @floatCast(@log(sum)));
            for (0..cols) |c| {
                const v = x_t.readLogical(base + c);
                out.data[base + c] = @max(v - lse, clamp_min);
            }
        }
        const rg = self.nodes.items[x].requires_grad;
        return try self.addNode(out.tensor, rg, .{ .log_softmax = .{ .clamp_min = clamp_min } }, &[_]NodeId{x});
    }

    fn backwardLogSoftmax(self: *Graph, id: NodeId, g: []const f32, ctx: LogSoftmaxCtx) !void {
        const x = self.nodes.items[id].parents[0];
        const gx = (try self.parentGrad(x)) orelse return;
        const x_t = self.nodes.items[x].tensor;
        const rank = x_t.shape.len;
        const cols = x_t.shape[rank - 1];
        const rows = x_t.numel() / cols;
        // qad_v6 rows are logits rows; recompute stable lse from x.
        for (0..rows) |r| {
            const base = r * cols;
            var mx: f32 = x_t.readLogical(base);
            for (1..cols) |c| {
                const v = x_t.readLogical(base + c);
                if (v > mx) mx = v;
            }
            var sum: f64 = 0.0;
            for (0..cols) |c| {
                const v = x_t.readLogical(base + c);
                sum += @exp(@as(f64, @floatCast(v - mx)));
            }
            const lse: f32 = mx + @as(f32, @floatCast(@log(sum)));
            var grad_sum: f64 = 0.0;
            for (0..cols) |c| {
                const v = x_t.readLogical(base + c);
                const raw = v - lse;
                if (raw >= ctx.clamp_min) grad_sum += @as(f64, @floatCast(g[base + c]));
            }
            for (0..cols) |c| {
                const v = x_t.readLogical(base + c);
                const raw = v - lse;
                const gpre: f64 = if (raw >= ctx.clamp_min) @as(f64, @floatCast(g[base + c])) else 0.0;
                const prob = @exp(@as(f64, @floatCast(raw)));
                gx[base + c] += @floatCast(gpre - prob * grad_sum);
            }
        }
    }

    // -----------------------------------------------------------------------
    // RMSNorm / LayerNorm
    // -----------------------------------------------------------------------

    pub fn rmsNorm(self: *Graph, x: NodeId, options: RmsNormOptions) !NodeId {
        try self.checkNode(x);
        const x_t = self.nodes.items[x].tensor;
        const rank = x_t.shape.len;
        if (rank == 0) return error.InvalidRank;
        const cols = x_t.shape[rank - 1];
        if (cols == 0) return error.InvalidShape;
        const rows = x_t.numel() / cols;
        var w_t: ?Tensor = null;
        var weight_idx: ?u8 = null;
        var parents: [3]NodeId = undefined;
        var num_parents: usize = 0;
        parents[num_parents] = x;
        num_parents += 1;
        if (options.weight) |w_id| {
            try self.checkNode(w_id);
            const wt = self.nodes.items[w_id].tensor;
            if (wt.numel() != cols) return error.ShapeMismatch;
            w_t = wt;
            weight_idx = @intCast(num_parents);
            parents[num_parents] = w_id;
            num_parents += 1;
        }
        const out = try self.allocOutputF32(x_t.shape);
        const eps_f: f64 = @floatCast(options.eps);
        const inv_cols: f64 = 1.0 / @as(f64, @floatFromInt(cols));
        for (0..rows) |r| {
            const base = r * cols;
            var sum_sq: f64 = 0.0;
            for (0..cols) |c| {
                const xv: f64 = @floatCast(x_t.readLogical(base + c));
                sum_sq += xv * xv;
            }
            const inv: f64 = 1.0 / @sqrt(sum_sq * inv_cols + eps_f);
            for (0..cols) |c| {
                const xv: f64 = @floatCast(x_t.readLogical(base + c));
                const wv: f64 = if (w_t) |wt| @floatCast(wt.readLogical(c)) else 1.0;
                out.data[base + c] = @floatCast(xv * inv * wv);
            }
        }
        var rg = self.nodes.items[x].requires_grad;
        if (options.weight) |w_id| rg = rg or self.nodes.items[w_id].requires_grad;
        const ctx = NormCtx{ .eps = options.eps, .weight_parent = weight_idx };
        return try self.addNode(out.tensor, rg, .{ .rms_norm = ctx }, parents[0..num_parents]);
    }

    fn backwardRmsNorm(self: *Graph, id: NodeId, g: []const f32, ctx: NormCtx) !void {
        const x = self.nodes.items[id].parents[0];
        const gx = try self.parentGrad(x);
        var gw: ?[]f32 = null;
        if (ctx.weight_parent) |wi| {
            gw = try self.parentGrad(self.nodes.items[id].parents[wi]);
        }
        if (gx == null and gw == null) return;
        const x_t = self.nodes.items[x].tensor;
        const rank = x_t.shape.len;
        const cols = x_t.shape[rank - 1];
        const rows = x_t.numel() / cols;
        var w_t: ?Tensor = null;
        if (ctx.weight_parent) |wi| w_t = self.nodes.items[self.nodes.items[id].parents[wi]].tensor;
        const eps_f: f64 = @floatCast(ctx.eps);
        const inv_cols: f64 = 1.0 / @as(f64, @floatFromInt(cols));
        for (0..rows) |r| {
            const base = r * cols;
            var sum_sq: f64 = 0.0;
            for (0..cols) |c| {
                const xv: f64 = @floatCast(x_t.readLogical(base + c));
                sum_sq += xv * xv;
            }
            const inv: f64 = 1.0 / @sqrt(sum_sq * inv_cols + eps_f);
            var dot_y: f64 = 0.0;
            for (0..cols) |c| {
                const xv: f64 = @floatCast(x_t.readLogical(base + c));
                const wv: f64 = if (w_t) |wt| @floatCast(wt.readLogical(c)) else 1.0;
                const gv: f64 = @floatCast(g[base + c]);
                const xhat = xv * inv;
                dot_y += gv * xhat * wv;
                if (gw) |pgw| pgw[c] += @floatCast(gv * xhat);
            }
            if (gx) |pgx| {
                for (0..cols) |c| {
                    const xv: f64 = @floatCast(x_t.readLogical(base + c));
                    const wv: f64 = if (w_t) |wt| @floatCast(wt.readLogical(c)) else 1.0;
                    const gv: f64 = @floatCast(g[base + c]);
                    const xhat = xv * inv;
                    const dx = inv * (gv * wv - xhat * inv_cols * dot_y);
                    pgx[base + c] += @floatCast(dx);
                }
            }
        }
    }

    pub fn layerNorm(self: *Graph, x: NodeId, options: LayerNormOptions) !NodeId {
        try self.checkNode(x);
        const x_t = self.nodes.items[x].tensor;
        const rank = x_t.shape.len;
        if (rank == 0) return error.InvalidRank;
        const cols = x_t.shape[rank - 1];
        if (cols == 0) return error.InvalidShape;
        const rows = x_t.numel() / cols;
        var w_t: ?Tensor = null;
        var b_t: ?Tensor = null;
        var weight_idx: ?u8 = null;
        var bias_idx: ?u8 = null;
        var parents: [3]NodeId = undefined;
        var num_parents: usize = 0;
        parents[num_parents] = x;
        num_parents += 1;
        if (options.weight) |w_id| {
            try self.checkNode(w_id);
            const wt = self.nodes.items[w_id].tensor;
            if (wt.numel() != cols) return error.ShapeMismatch;
            w_t = wt;
            weight_idx = @intCast(num_parents);
            parents[num_parents] = w_id;
            num_parents += 1;
        }
        if (options.bias) |b_id| {
            try self.checkNode(b_id);
            const bt = self.nodes.items[b_id].tensor;
            if (bt.numel() != cols) return error.ShapeMismatch;
            b_t = bt;
            bias_idx = @intCast(num_parents);
            parents[num_parents] = b_id;
            num_parents += 1;
        }
        const out = try self.allocOutputF32(x_t.shape);
        const eps_f: f64 = @floatCast(options.eps);
        const n_f: f64 = @floatFromInt(cols);
        for (0..rows) |r| {
            const base = r * cols;
            var sum: f64 = 0.0;
            for (0..cols) |c| sum += @as(f64, @floatCast(x_t.readLogical(base + c)));
            const mean = sum / n_f;
            var var_sum: f64 = 0.0;
            for (0..cols) |c| {
                const d = @as(f64, @floatCast(x_t.readLogical(base + c))) - mean;
                var_sum += d * d;
            }
            const inv: f64 = 1.0 / @sqrt(var_sum / n_f + eps_f);
            for (0..cols) |c| {
                const xv: f64 = @floatCast(x_t.readLogical(base + c));
                const xhat = (xv - mean) * inv;
                const wv: f64 = if (w_t) |wt| @floatCast(wt.readLogical(c)) else 1.0;
                const bv: f64 = if (b_t) |bt| @floatCast(bt.readLogical(c)) else 0.0;
                out.data[base + c] = @floatCast(xhat * wv + bv);
            }
        }
        var rg = self.nodes.items[x].requires_grad;
        if (options.weight) |w_id| rg = rg or self.nodes.items[w_id].requires_grad;
        if (options.bias) |b_id| rg = rg or self.nodes.items[b_id].requires_grad;
        const ctx = NormCtx{
            .eps = options.eps,
            .weight_parent = weight_idx,
            .bias_parent = bias_idx,
        };
        return try self.addNode(out.tensor, rg, .{ .layer_norm = ctx }, parents[0..num_parents]);
    }

    fn backwardLayerNorm(self: *Graph, id: NodeId, g: []const f32, ctx: NormCtx) !void {
        const x = self.nodes.items[id].parents[0];
        const gx = try self.parentGrad(x);
        var gw: ?[]f32 = null;
        if (ctx.weight_parent) |wi| gw = try self.parentGrad(self.nodes.items[id].parents[wi]);
        var gb: ?[]f32 = null;
        if (ctx.bias_parent) |bi| gb = try self.parentGrad(self.nodes.items[id].parents[bi]);
        if (gx == null and gw == null and gb == null) return;
        const x_t = self.nodes.items[x].tensor;
        const rank = x_t.shape.len;
        const cols = x_t.shape[rank - 1];
        const rows = x_t.numel() / cols;
        var w_t: ?Tensor = null;
        if (ctx.weight_parent) |wi| w_t = self.nodes.items[self.nodes.items[id].parents[wi]].tensor;
        const eps_f: f64 = @floatCast(ctx.eps);
        const n_f: f64 = @floatFromInt(cols);
        for (0..rows) |r| {
            const base = r * cols;
            var sum: f64 = 0.0;
            for (0..cols) |c| sum += @as(f64, @floatCast(x_t.readLogical(base + c)));
            const mean = sum / n_f;
            var var_sum: f64 = 0.0;
            for (0..cols) |c| {
                const d = @as(f64, @floatCast(x_t.readLogical(base + c))) - mean;
                var_sum += d * d;
            }
            const inv: f64 = 1.0 / @sqrt(var_sum / n_f + eps_f);
            var sum_dxhat: f64 = 0.0;
            var sum_dxhat_xhat: f64 = 0.0;
            for (0..cols) |c| {
                const xv: f64 = @floatCast(x_t.readLogical(base + c));
                const xhat = (xv - mean) * inv;
                const wv: f64 = if (w_t) |wt| @floatCast(wt.readLogical(c)) else 1.0;
                const gv: f64 = @floatCast(g[base + c]);
                const dxhat = gv * wv;
                sum_dxhat += dxhat;
                sum_dxhat_xhat += dxhat * xhat;
                if (gw) |pgw| pgw[c] += @floatCast(gv * xhat);
                if (gb) |pgb| pgb[c] += g[base + c];
            }
            if (gx) |pgx| {
                for (0..cols) |c| {
                    const xv: f64 = @floatCast(x_t.readLogical(base + c));
                    const xhat = (xv - mean) * inv;
                    const wv: f64 = if (w_t) |wt| @floatCast(wt.readLogical(c)) else 1.0;
                    const gv: f64 = @floatCast(g[base + c]);
                    const dxhat = gv * wv;
                    const dx = (inv / n_f) * (n_f * dxhat - sum_dxhat - xhat * sum_dxhat_xhat);
                    pgx[base + c] += @floatCast(dx);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // SiLU / SwiGLU
    // -----------------------------------------------------------------------

    fn sigmoidF64(x: f64) f64 {
        return 1.0 / (1.0 + @exp(-x));
    }

    fn siluF64(x: f64) f64 {
        return x * sigmoidF64(x);
    }

    fn siluGradF64(x: f64) f64 {
        const s = sigmoidF64(x);
        return s * (1.0 + x * (1.0 - s));
    }

    pub fn silu(self: *Graph, x: NodeId) !NodeId {
        try self.checkNode(x);
        const x_t = self.nodes.items[x].tensor;
        const out = try self.allocOutputF32(x_t.shape);
        for (out.data, 0..) |*o, i| {
            const xv: f64 = @floatCast(x_t.readLogical(i));
            o.* = @floatCast(siluF64(xv));
        }
        const rg = self.nodes.items[x].requires_grad;
        return try self.addNode(out.tensor, rg, .silu, &[_]NodeId{x});
    }

    fn backwardSilu(self: *Graph, id: NodeId, g: []const f32) !void {
        const x = self.nodes.items[id].parents[0];
        const gx = (try self.parentGrad(x)) orelse return;
        const x_t = self.nodes.items[x].tensor;
        for (g, 0..) |gv, i| {
            const xv: f64 = @floatCast(x_t.readLogical(i));
            gx[i] += @floatCast(@as(f64, @floatCast(gv)) * siluGradF64(xv));
        }
    }

    pub fn swiglu(self: *Graph, gate: NodeId, up: NodeId, options: SwiGluOptions) !NodeId {
        try self.checkNode(gate);
        try self.checkNode(up);
        const gate_t = self.nodes.items[gate].tensor;
        const up_t = self.nodes.items[up].tensor;
        if (!shapesEqual(gate_t.shape, up_t.shape)) return error.ShapeMismatch;
        const out = try self.allocOutputF32(gate_t.shape);
        const lim: ?f64 = if (options.clamp_limit) |l| @floatCast(l) else null;
        for (out.data, 0..) |*o, i| {
            const gv: f64 = @floatCast(gate_t.readLogical(i));
            const uv: f64 = @floatCast(up_t.readLogical(i));
            var geff = gv;
            var ueff = uv;
            if (lim) |l| {
                if (geff > l) geff = l;
                if (ueff > l) ueff = l;
                if (ueff < -l) ueff = -l;
            }
            o.* = @floatCast(siluF64(geff) * ueff);
        }
        const rg = self.nodes.items[gate].requires_grad or self.nodes.items[up].requires_grad;
        return try self.addNode(out.tensor, rg, .{ .swiglu = .{ .clamp_limit = options.clamp_limit } }, &[_]NodeId{ gate, up });
    }

    fn backwardSwiGlu(self: *Graph, id: NodeId, g: []const f32, ctx: SwiGluCtx) !void {
        const gate = self.nodes.items[id].parents[0];
        const up = self.nodes.items[id].parents[1];
        const ggate = try self.parentGrad(gate);
        const gup = try self.parentGrad(up);
        if (ggate == null and gup == null) return;
        const gate_t = self.nodes.items[gate].tensor;
        const up_t = self.nodes.items[up].tensor;
        const lim: ?f64 = if (ctx.clamp_limit) |l| @floatCast(l) else null;
        for (g, 0..) |gv_f32, i| {
            const gv: f64 = @floatCast(gate_t.readLogical(i));
            const uv: f64 = @floatCast(up_t.readLogical(i));
            const go: f64 = @floatCast(gv_f32);
            var geff = gv;
            var ueff = uv;
            var mask_g: f64 = 1.0;
            var mask_u: f64 = 1.0;
            if (lim) |l| {
                if (geff > l) {
                    geff = l;
                    mask_g = 0.0;
                }
                if (ueff > l) {
                    ueff = l;
                    mask_u = 0.0;
                } else if (ueff < -l) {
                    ueff = -l;
                    mask_u = 0.0;
                }
            }
            if (ggate) |pgg| pgg[i] += @floatCast(go * mask_g * siluGradF64(geff) * ueff);
            if (gup) |pgu| pgu[i] += @floatCast(go * mask_u * siluF64(geff));
        }
    }

    // -----------------------------------------------------------------------
    // gather / index
    // -----------------------------------------------------------------------

    pub fn gatherRows(self: *Graph, x: NodeId, indices: []const u32) !NodeId {
        try self.checkNode(x);
        if (self.nodes.items[x].tensor.shape.len == 0) return error.InvalidRank;
        return self.gatherAxis(x, 0, indices);
    }

    pub fn gatherAxis(self: *Graph, x: NodeId, axis: usize, indices: []const u32) !NodeId {
        try self.checkNode(x);
        const x_t = self.nodes.items[x].tensor;
        const rank = x_t.shape.len;
        if (rank == 0 or axis >= rank) return error.InvalidAxis;
        const axis_dim = x_t.shape[axis];
        for (indices) |idx| {
            if (@as(usize, idx) >= axis_dim) return error.IndexOutOfBounds;
        }
        var out_shape: [max_rank]usize = undefined;
        @memcpy(out_shape[0..rank], x_t.shape);
        out_shape[axis] = indices.len;
        const out = try self.allocOutputF32(out_shape[0..rank]);
        const leading = try productRange(x_t.shape, 0, axis);
        const trailing = try productRange(x_t.shape, axis + 1, rank);
        for (0..leading) |lead| {
            for (0..indices.len) |pos| {
                const src_axis = @as(usize, indices[pos]);
                for (0..trailing) |t| {
                    const out_lin = (lead * indices.len + pos) * trailing + t;
                    const in_lin = (lead * axis_dim + src_axis) * trailing + t;
                    out.data[out_lin] = x_t.readLogical(in_lin);
                }
            }
        }
        const idx_copy = try self.alloc().dupe(u32, indices);
        const rg = self.nodes.items[x].requires_grad;
        const ctx = GatherAxisCtx{ .axis = axis, .indices = idx_copy };
        return try self.addNode(out.tensor, rg, .{ .gather_axis = ctx }, &[_]NodeId{x});
    }

    fn backwardGatherAxis(self: *Graph, id: NodeId, g: []const f32, ctx: GatherAxisCtx) !void {
        const x = self.nodes.items[id].parents[0];
        const gx = (try self.parentGrad(x)) orelse return;
        const x_t = self.nodes.items[x].tensor;
        const rank = x_t.shape.len;
        const axis_dim = x_t.shape[ctx.axis];
        const leading = try productRange(x_t.shape, 0, ctx.axis);
        const trailing = try productRange(x_t.shape, ctx.axis + 1, rank);
        for (0..leading) |lead| {
            for (0..ctx.indices.len) |pos| {
                const src_axis = @as(usize, ctx.indices[pos]);
                for (0..trailing) |t| {
                    const out_lin = (lead * ctx.indices.len + pos) * trailing + t;
                    const in_lin = (lead * axis_dim + src_axis) * trailing + t;
                    gx[in_lin] += g[out_lin];
                }
            }
        }
    }

    pub fn gatherFlat(self: *Graph, x: NodeId, indices: []const u32) !NodeId {
        try self.checkNode(x);
        const x_t = self.nodes.items[x].tensor;
        const n_src = x_t.numel();
        for (indices) |idx| {
            if (@as(usize, idx) >= n_src) return error.IndexOutOfBounds;
        }
        const out_shape = [_]usize{indices.len};
        const out = try self.allocOutputF32(&out_shape);
        for (out.data, 0..) |*o, i| o.* = x_t.readLogical(@as(usize, indices[i]));
        const idx_copy = try self.alloc().dupe(u32, indices);
        const rg = self.nodes.items[x].requires_grad;
        return try self.addNode(out.tensor, rg, .{ .gather_flat = .{ .indices = idx_copy } }, &[_]NodeId{x});
    }

    fn backwardGatherFlat(self: *Graph, id: NodeId, g: []const f32, ctx: GatherFlatCtx) !void {
        const x = self.nodes.items[id].parents[0];
        const gx = (try self.parentGrad(x)) orelse return;
        for (g, 0..) |gv, i| gx[@as(usize, ctx.indices[i])] += gv;
    }

    // -----------------------------------------------------------------------
    // conv1d (channels-last [batch, length, channels] or [length, channels])
    // -----------------------------------------------------------------------

    pub fn conv1d(self: *Graph, x: NodeId, weight: NodeId, bias: ?NodeId, options: Conv1dOptions) !NodeId {
        try self.checkNode(x);
        try self.checkNode(weight);
        const x_t = self.nodes.items[x].tensor;
        const w_t = self.nodes.items[weight].tensor;
        if (x_t.shape.len != 2 and x_t.shape.len != 3) return error.InvalidRank;
        if (w_t.shape.len != 3) return error.InvalidRank;
        if (options.stride == 0 or options.dilation == 0 or options.groups == 0) return error.InvalidConvGeometry;
        const batched = x_t.shape.len == 3;
        const batch: usize = if (batched) x_t.shape[0] else 1;
        const in_len: usize = if (batched) x_t.shape[1] else x_t.shape[0];
        const c_in: usize = if (batched) x_t.shape[2] else x_t.shape[1];
        const c_out = w_t.shape[0];
        const c_in_g = w_t.shape[1];
        const kernel = w_t.shape[2];
        if (kernel == 0 or c_out == 0 or c_in == 0) return error.InvalidConvGeometry;
        if (c_in % options.groups != 0 or c_out % options.groups != 0) return error.InvalidConvGeometry;
        const c_in_per_group = c_in / options.groups;
        if (c_in_g != c_in_per_group) return error.ShapeMismatch;
        var bias_t: ?Tensor = null;
        var parents: [3]NodeId = undefined;
        var num_parents: usize = 0;
        parents[num_parents] = x;
        num_parents += 1;
        parents[num_parents] = weight;
        num_parents += 1;
        if (bias) |b_id| {
            try self.checkNode(b_id);
            const bt = self.nodes.items[b_id].tensor;
            if (bt.numel() != c_out) return error.ShapeMismatch;
            bias_t = bt;
            parents[num_parents] = b_id;
            num_parents += 1;
        }
        const span = std.math.mul(usize, options.dilation, kernel - 1) catch return error.InvalidConvGeometry;
        const kernel_span = span + 1;
        const padded_before = std.math.add(usize, in_len, options.pad_left) catch return error.InvalidConvGeometry;
        const padded = std.math.add(usize, padded_before, options.pad_right) catch return error.InvalidConvGeometry;
        if (padded < kernel_span) return error.InvalidConvGeometry;
        const out_len = (padded - kernel_span) / options.stride + 1;
        var out_shape_buf: [3]usize = undefined;
        var out_shape: []const usize = undefined;
        if (batched) {
            out_shape_buf = .{ batch, out_len, c_out };
            out_shape = out_shape_buf[0..3];
        } else {
            out_shape_buf = .{ out_len, c_out, 0 };
            out_shape = out_shape_buf[0..2];
        }
        const out = try self.allocOutputF32(out_shape);
        const out_per_group = c_out / options.groups;
        for (0..batch) |n| {
            for (0..out_len) |t| {
                for (0..c_out) |co| {
                    const group = co / out_per_group;
                    var acc: f32 = if (bias_t) |bt| bt.readLogical(co) else 0.0;
                    for (0..c_in_per_group) |ci_local| {
                        const ci = group * c_in_per_group + ci_local;
                        for (0..kernel) |k| {
                            const shifted = t * options.stride + k * options.dilation;
                            if (shifted < options.pad_left) continue;
                            const pos = shifted - options.pad_left;
                            if (pos >= in_len) continue;
                            const x_lin = if (batched)
                                (n * in_len + pos) * c_in + ci
                            else
                                pos * c_in + ci;
                            const w_lin = (co * c_in_per_group + ci_local) * kernel + k;
                            acc += x_t.readLogical(x_lin) * w_t.readLogical(w_lin);
                        }
                    }
                    const out_lin = if (batched)
                        (n * out_len + t) * c_out + co
                    else
                        t * c_out + co;
                    out.data[out_lin] = acc;
                }
            }
        }
        var rg = self.nodes.items[x].requires_grad or self.nodes.items[weight].requires_grad;
        if (bias) |b_id| rg = rg or self.nodes.items[b_id].requires_grad;
        const ctx = Conv1dCtx{
            .stride = options.stride,
            .dilation = options.dilation,
            .pad_left = options.pad_left,
            .pad_right = options.pad_right,
            .groups = options.groups,
            .batch = batch,
            .in_len = in_len,
            .c_in = c_in,
            .out_len = out_len,
            .c_out = c_out,
            .kernel = kernel,
            .c_in_per_group = c_in_per_group,
            .batched = batched,
        };
        return try self.addNode(out.tensor, rg, .{ .conv1d = ctx }, parents[0..num_parents]);
    }

    fn backwardConv1d(self: *Graph, id: NodeId, g: []const f32, ctx: Conv1dCtx) !void {
        const x = self.nodes.items[id].parents[0];
        const weight = self.nodes.items[id].parents[1];
        const gx = try self.parentGrad(x);
        const gw = try self.parentGrad(weight);
        var gb: ?[]f32 = null;
        if (self.nodes.items[id].num_parents > 2) {
            gb = try self.parentGrad(self.nodes.items[id].parents[2]);
        }
        if (gx == null and gw == null and gb == null) return;
        const x_t = self.nodes.items[x].tensor;
        const w_t = self.nodes.items[weight].tensor;
        const out_per_group = ctx.c_out / ctx.groups;
        for (0..ctx.batch) |n| {
            for (0..ctx.out_len) |t| {
                for (0..ctx.c_out) |co| {
                    const out_lin = if (ctx.batched)
                        (n * ctx.out_len + t) * ctx.c_out + co
                    else
                        t * ctx.c_out + co;
                    const gv = g[out_lin];
                    if (gv == 0.0) continue;
                    if (gb) |pgb| pgb[co] += gv;
                    const group = co / out_per_group;
                    for (0..ctx.c_in_per_group) |ci_local| {
                        const ci = group * ctx.c_in_per_group + ci_local;
                        for (0..ctx.kernel) |k| {
                            const shifted = t * ctx.stride + k * ctx.dilation;
                            if (shifted < ctx.pad_left) continue;
                            const pos = shifted - ctx.pad_left;
                            if (pos >= ctx.in_len) continue;
                            const x_lin = if (ctx.batched)
                                (n * ctx.in_len + pos) * ctx.c_in + ci
                            else
                                pos * ctx.c_in + ci;
                            const w_lin = (co * ctx.c_in_per_group + ci_local) * ctx.kernel + k;
                            if (gx) |pgx| pgx[x_lin] += gv * w_t.readLogical(w_lin);
                            if (gw) |pgw| pgw[w_lin] += gv * x_t.readLogical(x_lin);
                        }
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // KL loss
    // -----------------------------------------------------------------------

    /// `F.kl_div(student_logp, teacher_logp, log_target=True, reduction="batchmean") / max(seq, 1)`
    /// over matching `[batch, seq, vocab]` (or any shape with the same numel).
    /// Backward is provided for both student and teacher inputs.
    pub fn klDivLogTargetBatchmean(
        self: *Graph,
        student_logp: NodeId,
        teacher_logp: NodeId,
        batch: usize,
        seq: usize,
        vocab: usize,
    ) !NodeId {
        try self.checkNode(student_logp);
        try self.checkNode(teacher_logp);
        if (batch == 0 or vocab == 0) return error.InvalidShape;
        const expected = std.math.mul(usize, std.math.mul(usize, batch, seq) catch return error.ShapeOverflow, vocab) catch return error.ShapeOverflow;
        const s_t = self.nodes.items[student_logp].tensor;
        const t_t = self.nodes.items[teacher_logp].tensor;
        if (!shapesEqual(s_t.shape, t_t.shape)) return error.ShapeMismatch;
        if (s_t.numel() != expected) return error.InvalidShape;
        const denom: f64 = @floatFromInt(batch * @max(seq, 1));
        var sum: f64 = 0.0;
        for (0..expected) |i| {
            const sv: f64 = @floatCast(s_t.readLogical(i));
            const tv: f64 = @floatCast(t_t.readLogical(i));
            sum += @exp(tv) * (tv - sv);
        }
        const out_shape = [_]usize{1};
        const out = try self.allocOutputF32(&out_shape);
        out.data[0] = @floatCast(sum / denom);
        const rg = self.nodes.items[student_logp].requires_grad or self.nodes.items[teacher_logp].requires_grad;
        return try self.addNode(out.tensor, rg, .{ .kl_div = .{ .denom = denom } }, &[_]NodeId{ student_logp, teacher_logp });
    }

    fn backwardKlDiv(self: *Graph, id: NodeId, g: []const f32, ctx: KlCtx) !void {
        const student = self.nodes.items[id].parents[0];
        const teacher = self.nodes.items[id].parents[1];
        const gs = try self.parentGrad(student);
        const gt = try self.parentGrad(teacher);
        if (gs == null and gt == null) return;
        const s_t = self.nodes.items[student].tensor;
        const t_t = self.nodes.items[teacher].tensor;
        const n = s_t.numel();
        const seed: f64 = @floatCast(g[0]);
        for (0..n) |i| {
            const sv: f64 = @floatCast(s_t.readLogical(i));
            const tv: f64 = @floatCast(t_t.readLogical(i));
            const et = @exp(tv);
            if (gs) |pgs| pgs[i] += @floatCast(-seed * et / ctx.denom);
            if (gt) |pgt| pgt[i] += @floatCast(seed * et * (tv - sv + 1.0) / ctx.denom);
        }
    }

    /// Full teacher->student KL from raw logits with clamped log-softmax on both
    /// sides, matching the QAD v6 objective composition.
    pub fn klLoss(
        self: *Graph,
        student_logits: NodeId,
        teacher_logits: NodeId,
        batch: usize,
        seq: usize,
        vocab: usize,
        clamp_min: f32,
    ) !NodeId {
        try self.checkNode(student_logits);
        try self.checkNode(teacher_logits);
        if (!shapesEqual(self.nodes.items[student_logits].tensor.shape, self.nodes.items[teacher_logits].tensor.shape)) {
            return error.ShapeMismatch;
        }
        const s_lp = try self.logSoftmaxClamped(student_logits, clamp_min);
        const t_lp = try self.logSoftmaxClamped(teacher_logits, clamp_min);
        return self.klDivLogTargetBatchmean(s_lp, t_lp, batch, seq, vocab);
    }
};

// ---------------------------------------------------------------------------
// AdamW updater for QAD row scales and LUTs
// ---------------------------------------------------------------------------

pub const QAD_ADAM_BETA1: f32 = 0.9;
pub const QAD_ADAM_BETA2: f32 = 0.999;
pub const QAD_ADAM_EPS: f32 = 1e-8;
pub const QAD_WEIGHT_DECAY: f32 = 0.0;
pub const QAD_CLIP_NORM: f32 = 1.0;
pub const QAD_SCALE_MIN: f32 = 0.5;
pub const QAD_SCALE_MAX: f32 = 2.0;
pub const QAD_CB3_BOUND_DELTA: f32 = 4.0;
pub const QAD_CB3_A_FLOOR: f32 = 1.0;
pub const QAD_CB3_A_CEIL: f32 = 64.0;
pub const QAD_CB3_B_FLOOR: f32 = 1.0;
pub const QAD_CB3_B_CEIL: f32 = 36.0;

pub const ParamKind = enum { row_scale, lut, generic };

pub const ParamSpec = struct {
    name: []const u8 = "",
    kind: ParamKind = .generic,
    data: []f32,
    grad: []f32,
    lr: f32,
    /// When null, `AdamWOptions.weight_decay` is used.
    weight_decay: ?f32 = null,
    min_value: ?f32 = null,
    max_value: ?f32 = null,
    /// Optional per-element bounds, taking precedence over scalar bounds.
    min_values: ?[]const f32 = null,
    max_values: ?[]const f32 = null,
};

pub const AdamWOptions = struct {
    beta1: f32 = QAD_ADAM_BETA1,
    beta2: f32 = QAD_ADAM_BETA2,
    eps: f32 = QAD_ADAM_EPS,
    weight_decay: f32 = QAD_WEIGHT_DECAY,
};

pub const UpdaterParam = struct {
    name: []const u8,
    kind: ParamKind,
    data: []f32,
    grad: []f32,
    exp_avg: []f32,
    exp_avg_sq: []f32,
    base_lr: f32,
    lr: f32,
    weight_decay: f32,
    min_value: ?f32,
    max_value: ?f32,
    min_values: ?[]const f32,
    max_values: ?[]const f32,
};

pub const AdamW = struct {
    allocator: std.mem.Allocator,
    params: []UpdaterParam,
    step_index: u64,
    beta1: f32,
    beta2: f32,
    eps: f32,

    pub fn init(allocator: std.mem.Allocator, specs: []const ParamSpec, options: AdamWOptions) !AdamW {
        const params = try allocator.alloc(UpdaterParam, specs.len);
        var initialized: usize = 0;
        errdefer {
            for (params[0..initialized]) |p| {
                allocator.free(p.exp_avg);
                allocator.free(p.exp_avg_sq);
            }
            allocator.free(params);
        }
        for (specs, 0..) |sp, i| {
            if (sp.data.len != sp.grad.len) return error.InvalidGradShape;
            if (sp.min_values) |bounds| {
                if (bounds.len != sp.data.len) return error.InvalidBounds;
            }
            if (sp.max_values) |bounds| {
                if (bounds.len != sp.data.len) return error.InvalidBounds;
            }
            for (0..sp.data.len) |idx| {
                const lo = resolveLowerSpec(sp, idx);
                const hi = resolveUpperSpec(sp, idx);
                if (lo > hi) return error.InvalidBounds;
            }
            const m = try allocator.alloc(f32, sp.data.len);
            errdefer allocator.free(m);
            const v = try allocator.alloc(f32, sp.data.len);
            errdefer allocator.free(v);
            @memset(m, 0.0);
            @memset(v, 0.0);
            params[i] = .{
                .name = sp.name,
                .kind = sp.kind,
                .data = sp.data,
                .grad = sp.grad,
                .exp_avg = m,
                .exp_avg_sq = v,
                .base_lr = sp.lr,
                .lr = sp.lr,
                .weight_decay = sp.weight_decay orelse options.weight_decay,
                .min_value = sp.min_value,
                .max_value = sp.max_value,
                .min_values = sp.min_values,
                .max_values = sp.max_values,
            };
            initialized = i + 1;
        }
        return .{
            .allocator = allocator,
            .params = params,
            .step_index = 0,
            .beta1 = options.beta1,
            .beta2 = options.beta2,
            .eps = options.eps,
        };
    }

    pub fn deinit(self: *AdamW) void {
        for (self.params) |p| {
            self.allocator.free(p.exp_avg);
            self.allocator.free(p.exp_avg_sq);
        }
        self.allocator.free(self.params);
        self.* = undefined;
    }

    pub fn zeroGrad(self: *AdamW) void {
        for (self.params) |p| @memset(p.grad, 0.0);
    }

    fn resolveLower(p: UpdaterParam, idx: usize) f32 {
        if (p.min_values) |bounds| return bounds[idx];
        return p.min_value orelse -std.math.inf(f32);
    }

    fn resolveUpper(p: UpdaterParam, idx: usize) f32 {
        if (p.max_values) |bounds| return bounds[idx];
        return p.max_value orelse std.math.inf(f32);
    }

    /// torch.nn.utils.clip_grad_norm_ semantics over optimizer params.
    /// Returns total L2 norm before clipping.
    pub fn clipGradNorm(self: *AdamW, max_norm: f32) f32 {
        var sum_sq: f64 = 0.0;
        for (self.params) |p| {
            for (p.grad) |g| {
                const gf: f64 = @floatCast(g);
                sum_sq += gf * gf;
            }
        }
        const total: f32 = @floatCast(@sqrt(sum_sq));
        const clip_coef: f32 = max_norm / (total + 1e-6);
        const clamped_coef: f32 = @min(clip_coef, 1.0);
        if (clamped_coef < 1.0) {
            for (self.params) |p| {
                for (p.grad) |*g| g.* *= clamped_coef;
            }
        }
        return total;
    }

    /// CosineAnnealingLR per parameter based on its base_lr.
    pub fn setCosineLrs(self: *AdamW, step_idx: usize, t_max: usize, eta_min: f32) void {
        for (self.params) |*p| {
            if (t_max == 0) {
                p.lr = eta_min;
            } else {
                const phase = std.math.pi * @as(f64, @floatFromInt(step_idx)) / @as(f64, @floatFromInt(t_max));
                const factor: f64 = (1.0 + @cos(phase)) * 0.5;
                const eta: f64 = @floatCast(eta_min);
                const base: f64 = @floatCast(p.base_lr);
                p.lr = @floatCast(eta + (base - eta) * factor);
            }
        }
    }

    pub fn clampParams(self: *AdamW) void {
        for (self.params) |p| {
            for (0..p.data.len) |i| {
                var value = p.data[i];
                const lo = resolveLower(p, i);
                const hi = resolveUpper(p, i);
                if (value < lo) value = lo;
                if (value > hi) value = hi;
                p.data[i] = value;
            }
        }
    }

    pub fn step(self: *AdamW) void {
        const t: u64 = self.step_index + 1;
        self.step_index = t;
        const t_f: f64 = @floatFromInt(t);
        const beta1_f: f64 = @floatCast(self.beta1);
        const beta2_f: f64 = @floatCast(self.beta2);
        const bc1: f32 = @floatCast(1.0 - std.math.pow(f64, beta1_f, t_f));
        const bc2: f32 = @floatCast(1.0 - std.math.pow(f64, beta2_f, t_f));
        const bc2_sqrt: f32 = @sqrt(bc2);
        const one_minus_b1: f32 = 1.0 - self.beta1;
        const one_minus_b2: f32 = 1.0 - self.beta2;
        for (self.params) |p| {
            if (p.data.len == 0) continue;
            const step_size: f32 = p.lr / bc1;
            const decay: f32 = 1.0 - p.lr * p.weight_decay;
            for (0..p.data.len) |i| {
                const g = p.grad[i];
                const m = self.beta1 * p.exp_avg[i] + one_minus_b1 * g;
                const v = self.beta2 * p.exp_avg_sq[i] + one_minus_b2 * g * g;
                p.exp_avg[i] = m;
                p.exp_avg_sq[i] = v;
                const denom: f32 = (@sqrt(v) / bc2_sqrt) + self.eps;
                var param = p.data[i] * decay;
                param -= step_size * m / denom;
                const lo = resolveLower(p, i);
                const hi = resolveUpper(p, i);
                if (param < lo) param = lo;
                if (param > hi) param = hi;
                p.data[i] = param;
            }
        }
    }
};

fn resolveLowerSpec(sp: ParamSpec, idx: usize) f32 {
    if (sp.min_values) |bounds| return bounds[idx];
    return sp.min_value orelse -std.math.inf(f32);
}

fn resolveUpperSpec(sp: ParamSpec, idx: usize) f32 {
    if (sp.max_values) |bounds| return bounds[idx];
    return sp.max_value orelse std.math.inf(f32);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

fn expectClose(actual: f32, expected: f32, tol: f32) !void {
    if (@abs(actual - expected) > tol) {
        std.debug.print("expectClose mismatch: actual={e} expected={e} tol={e}\n", .{ actual, expected, tol });
        return error.TestUnexpectedResult;
    }
}

fn expectSliceClose(actual: []const f32, expected: []const f32, tol: f32) !void {
    try testing.expectEqual(expected.len, actual.len);
    for (expected, actual, 0..) |e, a, i| {
        if (@abs(a - e) > tol) {
            std.debug.print("expectSliceClose mismatch at {d}: actual={e} expected={e} tol={e}\n", .{ i, a, e, tol });
            return error.TestUnexpectedResult;
        }
    }
}

fn expectRelativeClose(actual: f32, expected: f32, tol: f64) !void {
    const a: f64 = @floatCast(actual);
    const e: f64 = @floatCast(expected);
    const diff = @abs(a - e);
    const scale = @max(@max(@abs(a), @abs(e)), 1e-6);
    if (diff > tol * scale + 1e-5) {
        std.debug.print("gradient mismatch: actual={e} numeric={e} diff={e} rel={e}\n", .{ a, e, diff, diff / scale });
        return error.TestUnexpectedResult;
    }
}

const TestOp = enum {
    matmul,
    add,
    mul,
    scale,
    transpose,
    softmax,
    softmax_axis,
    log_softmax_clamped,
    log_softmax,
    rms_norm,
    layer_norm,
    silu,
    swiglu,
    gather_axis,
    gather_rows,
    gather_flat,
    conv1d,
    kl_div,
    kl_loss,
};

const TestCtx = struct {
    op: TestOp,
    matmul_opts: MatmulOptions = .{},
    scale_factor: f32 = 1.0,
    axis: usize = 0,
    clamp_min: f32 = -100.0,
    has_weight: bool = false,
    has_bias: bool = false,
    eps: f32 = 1e-5,
    swiglu_opts: SwiGluOptions = .{},
    indices: []const u32 = &.{},
    conv_opts: Conv1dOptions = .{},
    batch: usize = 1,
    seq: usize = 1,
    vocab: usize = 1,
};

const TestBuildFn = *const fn (ctx: ?*anyopaque, g: *Graph, leaves: []const NodeId) anyerror!NodeId;

fn buildTestOp(ctx_ptr: ?*anyopaque, g: *Graph, leaves: []const NodeId) anyerror!NodeId {
    const ctx: *const TestCtx = @ptrCast(@alignCast(ctx_ptr.?));
    switch (ctx.op) {
        .matmul => return g.matmul(leaves[0], leaves[1], ctx.matmul_opts),
        .add => return g.add(leaves[0], leaves[1]),
        .mul => return g.mul(leaves[0], leaves[1]),
        .scale => return g.scale(leaves[0], ctx.scale_factor),
        .transpose => return g.transpose(leaves[0]),
        .softmax => return g.softmax(leaves[0]),
        .softmax_axis => return g.softmaxAxis(leaves[0], ctx.axis),
        .log_softmax_clamped => return g.logSoftmaxClamped(leaves[0], ctx.clamp_min),
        .log_softmax => return g.logSoftmax(leaves[0]),
        .rms_norm => return g.rmsNorm(leaves[0], .{
            .weight = if (ctx.has_weight) leaves[1] else null,
            .eps = ctx.eps,
        }),
        .layer_norm => {
            var next: usize = 1;
            var weight: ?NodeId = null;
            if (ctx.has_weight) {
                weight = leaves[next];
                next += 1;
            }
            var bias: ?NodeId = null;
            if (ctx.has_bias) {
                bias = leaves[next];
                next += 1;
            }
            return g.layerNorm(leaves[0], .{ .weight = weight, .bias = bias, .eps = ctx.eps });
        },
        .silu => return g.silu(leaves[0]),
        .swiglu => return g.swiglu(leaves[0], leaves[1], ctx.swiglu_opts),
        .gather_axis => return g.gatherAxis(leaves[0], ctx.axis, ctx.indices),
        .gather_rows => return g.gatherRows(leaves[0], ctx.indices),
        .gather_flat => return g.gatherFlat(leaves[0], ctx.indices),
        .conv1d => return g.conv1d(leaves[0], leaves[1], if (ctx.has_bias) leaves[2] else null, ctx.conv_opts),
        .kl_div => return g.klDivLogTargetBatchmean(leaves[0], leaves[1], ctx.batch, ctx.seq, ctx.vocab),
        .kl_loss => return g.klLoss(leaves[0], leaves[1], ctx.batch, ctx.seq, ctx.vocab, ctx.clamp_min),
    }
}

const GradInput = struct {
    data: []f32,
    shape: []const usize,
};

fn forwardObjective(
    allocator: std.mem.Allocator,
    inputs: []const GradInput,
    ctx: *TestCtx,
    weights: []const f32,
) !f64 {
    var g = Graph.init(allocator);
    defer g.deinit();
    if (inputs.len > max_parents) return error.TooManyInputs;
    var leaves: [max_parents]NodeId = undefined;
    for (inputs, 0..) |inp, i| leaves[i] = try g.leafF32(inp.data, inp.shape, false);
    const out_id = try buildTestOp(ctx, &g, leaves[0..inputs.len]);
    const out_t = g.outputTensor(out_id);
    if (out_t.numel() != weights.len) return error.TestUnexpectedResult;
    var sum: f64 = 0.0;
    for (weights, 0..) |w, i| {
        sum += @as(f64, @floatCast(w)) * @as(f64, @floatCast(out_t.readLogical(i)));
    }
    return sum;
}

fn checkFiniteDiffGradients(
    allocator: std.mem.Allocator,
    inputs: []GradInput,
    ctx: *TestCtx,
) !void {
    const eps: f32 = 4e-3;
    if (inputs.len > max_parents) return error.TooManyInputs;

    // Discover output size and build a deterministic non-trivial upstream weight.
    var g_disc = Graph.init(allocator);
    defer g_disc.deinit();
    var leaf_disc: [max_parents]NodeId = undefined;
    for (inputs, 0..) |inp, i| leaf_disc[i] = try g_disc.leafF32(inp.data, inp.shape, false);
    const out_disc = try buildTestOp(ctx, &g_disc, leaf_disc[0..inputs.len]);
    const out_n = g_disc.outputTensor(out_disc).numel();
    const weights = try allocator.alloc(f32, out_n);
    defer allocator.free(weights);
    for (weights, 0..) |*w, i| {
        const k: f32 = @floatFromInt((i * 5 + 3) % 11);
        const base: f32 = 0.4 + 0.17 * k;
        w.* = if ((i % 4) == 0) -base else base;
        if (out_n == 1) w.* = 1.0;
    }

    // Analytical reverse-mode gradient.
    var g = Graph.init(allocator);
    defer g.deinit();
    var leaves: [max_parents]NodeId = undefined;
    for (inputs, 0..) |inp, i| leaves[i] = try g.leafF32(inp.data, inp.shape, true);
    const out_id = try buildTestOp(ctx, &g, leaves[0..inputs.len]);
    try g.backwardWithGrad(out_id, weights);
    const grads = try allocator.alloc([]f32, inputs.len);
    defer {
        for (grads) |slice| allocator.free(slice);
        allocator.free(grads);
    }
    for (inputs, 0..) |inp, i| {
        grads[i] = try allocator.alloc(f32, inp.data.len);
        const gs = g.gradSlice(leaves[i]) orelse return error.MissingGradient;
        if (gs.len != inp.data.len) return error.TestUnexpectedResult;
        @memcpy(grads[i], gs);
    }

    // Central finite differences for every input element.
    for (inputs, 0..) |inp, i| {
        _ = inp;
        for (0..inputs[i].data.len) |j| {
            const orig = inputs[i].data[j];
            inputs[i].data[j] = orig + eps;
            const lp = try forwardObjective(allocator, inputs, ctx, weights);
            inputs[i].data[j] = orig - eps;
            const lm = try forwardObjective(allocator, inputs, ctx, weights);
            inputs[i].data[j] = orig;
            const numeric: f64 = (lp - lm) / (2.0 * @as(f64, @floatCast(eps)));
            try expectRelativeClose(grads[i][j], @floatCast(numeric), 1e-3);
        }
    }
}

test "tensor f32/f16 storage views with shape strides offset" {
    const f32_data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const shape23 = [_]usize{ 2, 3 };
    const strides23 = [_]isize{ 3, 1 };
    const t = Tensor{
        .storage = .{ .f32 = f32_data[0..] },
        .shape = shape23[0..],
        .strides = strides23[0..],
    };
    try t.validate();
    try testing.expectEqual(DType.f32, t.dtype());
    try testing.expectEqual(@as(usize, 6), t.numel());
    try testing.expectEqual(@as(usize, 2), t.rank());
    try testing.expect(t.isContiguous());
    try expectSliceClose(t.contiguousF32().?, f32_data[0..], 0);

    const f16_data = [_]f16{ 1, 2, 3, 4, 5, 6 };
    const ft = Tensor{
        .storage = .{ .f16 = f16_data[0..] },
        .shape = shape23[0..],
        .strides = strides23[0..],
    };
    try ft.validate();
    try testing.expectEqual(DType.f16, ft.dtype());
    try testing.expect(ft.contiguousF32() == null);
    for (0..6) |i| try expectClose(ft.readLogical(i), f32_data[i], 0);

    const shape32 = [_]usize{ 3, 2 };
    const strides32 = [_]isize{ 1, 3 };
    const tr = Tensor{
        .storage = .{ .f32 = f32_data[0..] },
        .shape = shape32[0..],
        .strides = strides32[0..],
    };
    try tr.validate();
    try testing.expect(!tr.isContiguous());
    try testing.expect(tr.contiguousF32() == null);
    var buf: [6]f32 = undefined;
    try tr.copyToF32(buf[0..]);
    try expectSliceClose(buf[0..], &.{ 1, 4, 2, 5, 3, 6 }, 0);
    try expectClose(tr.readAt(&.{ 1, 1 }), 5.0, 0);

    const off_shape = [_]usize{2};
    const off_strides = [_]isize{1};
    const off_t = Tensor{
        .storage = .{ .f32 = f32_data[0..] },
        .shape = off_shape[0..],
        .strides = off_strides[0..],
        .offset = 2,
    };
    try off_t.validate();
    try expectClose(off_t.readLogical(0), 3.0, 0);
    try expectClose(off_t.readLogical(1), 4.0, 0);

    const bad_strides = [_]isize{ 10, 1 };
    const bad = Tensor{
        .storage = .{ .f32 = f32_data[0..] },
        .shape = shape23[0..],
        .strides = bad_strides[0..],
    };
    try testing.expectError(error.InvalidTensorView, bad.validate());
}

test "forward ops known values and layout handling" {
    const allocator = testing.allocator;
    var g = Graph.init(allocator);
    defer g.deinit();

    // matmul and transpose
    const x_data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const w_data = [_]f32{ 1, 0, 0, 1, 1, 1 };
    const x = try g.leafF32(x_data[0..], &.{ 2, 3 }, false);
    const w = try g.leafF32(w_data[0..], &.{ 3, 2 }, false);
    const y = try g.matmul(x, w, .{});
    try expectSliceClose(try g.outputF32(y), &.{ 4, 5, 10, 11 }, 1e-6);
    const yt = try g.transpose(y);
    try expectSliceClose(try g.outputF32(yt), &.{ 4, 10, 5, 11 }, 1e-6);

    // add/mul broadcasting and scalar scale
    const base_data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const base = try g.leafF32(base_data[0..], &.{ 2, 3 }, false);
    const bias_data = [_]f32{ 10, 20, 30 };
    const bias = try g.leafF32(bias_data[0..], &.{3}, false);
    const sum = try g.add(base, bias);
    try expectSliceClose(try g.outputF32(sum), &.{ 11, 22, 33, 14, 25, 36 }, 1e-6);
    const row_scale_data = [_]f32{ 2, 3 };
    const row_scale = try g.leafF32(row_scale_data[0..], &.{ 2, 1 }, false);
    const prod = try g.mul(sum, row_scale);
    try expectSliceClose(try g.outputF32(prod), &.{ 22, 44, 66, 42, 75, 108 }, 1e-6);
    const scaled = try g.scale(prod, 0.5);
    try expectSliceClose(try g.outputF32(scaled), &.{ 11, 22, 33, 21, 37.5, 54 }, 1e-6);

    // softmax last axis and softmax axis 0
    const logits_data = [_]f32{ 1, 2, 3, 0, 0, 0 };
    const logits = try g.leafF32(logits_data[0..], &.{ 2, 3 }, false);
    const sm = try g.softmax(logits);
    const sm_v = try g.outputF32(sm);
    try expectSliceClose(sm_v[0..3], &.{ 0.09003057, 0.24472847, 0.66524096 }, 1e-6);
    try expectSliceClose(sm_v[3..6], &.{ 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0 }, 1e-6);
    const sm_axis = try g.softmaxAxis(logits, 0);
    const sm_axis_v = try g.outputF32(sm_axis);
    try expectClose(sm_axis_v[0], 0.7310586, 1e-5);
    try expectClose(sm_axis_v[1], 0.8807971, 1e-5);
    try expectClose(sm_axis_v[3], 0.2689414, 1e-5);

    // log-softmax and clamp
    const lp = try g.logSoftmax(logits);
    const lp_v = try g.outputF32(lp);
    try expectClose(lp_v[0], -2.40760596, 1e-5);
    try expectClose(lp_v[1], -1.40760596, 1e-5);
    try expectClose(lp_v[2], -0.40760596, 1e-5);
    const lp_clamped = try g.logSoftmaxClamped(logits, -1.0);
    const lpc_v = try g.outputF32(lp_clamped);
    try expectClose(lpc_v[0], -1.0, 0);
    try expectClose(lpc_v[1], -1.0, 0);
    try expectClose(lpc_v[2], -0.40760596, 1e-5);

    // RMSNorm and LayerNorm
    const nx_data = [_]f32{ 1, 2, 3, 4, 2, 0, -2, 0 };
    const nw_data = [_]f32{ 1, 2, 1, 2 };
    const nb_data = [_]f32{ 0.5, -0.5, 0.25, 0.75 };
    const nx = try g.leafF32(nx_data[0..], &.{ 2, 4 }, false);
    const nw = try g.leafF32(nw_data[0..], &.{4}, false);
    const nb = try g.leafF32(nb_data[0..], &.{4}, false);
    const rms = try g.rmsNorm(nx, .{ .weight = nw, .eps = 1e-5 });
    const rms_v = try g.outputF32(rms);
    const rms_inv = @as(f32, @floatCast(1.0 / @sqrt(7.5 + 1e-5)));
    try expectClose(rms_v[0], 1.0 * rms_inv * 1.0, 1e-6);
    try expectClose(rms_v[1], 2.0 * rms_inv * 2.0, 1e-6);
    try expectClose(rms_v[2], 3.0 * rms_inv * 1.0, 1e-6);
    try expectClose(rms_v[3], 4.0 * rms_inv * 2.0, 1e-6);
    const ln = try g.layerNorm(nx, .{ .weight = nw, .bias = nb, .eps = 1e-5 });
    const ln_v = try g.outputF32(ln);
    const ln_inv = 1.0 / @sqrt(1.25 + 1e-5);
    const ln_xhat = [_]f64{ -1.5 * ln_inv, -0.5 * ln_inv, 0.5 * ln_inv, 1.5 * ln_inv };
    for (0..4) |i| {
        const expected: f32 = @floatCast(ln_xhat[i] * @as(f64, @floatCast(nw_data[i])) + @as(f64, @floatCast(nb_data[i])));
        try expectClose(ln_v[i], expected, 1e-5);
    }

    // SiLU and SwiGLU (plain and clamped)
    const sx_data = [_]f32{ -1, 0, 1 };
    const sx = try g.leafF32(sx_data[0..], &.{3}, false);
    const silu_out = try g.silu(sx);
    try expectSliceClose(try g.outputF32(silu_out), &.{ -0.2689414, 0.0, 0.7310586 }, 1e-5);
    const sg_data = [_]f32{1};
    const su_data = [_]f32{1};
    const sg = try g.leafF32(sg_data[0..], &.{1}, false);
    const su = try g.leafF32(su_data[0..], &.{1}, false);
    const sw = try g.swiglu(sg, su, .{});
    try expectSliceClose(try g.outputF32(sw), &.{0.7310586}, 1e-5);
    const cg_data = [_]f32{2};
    const cu_data = [_]f32{2};
    const cg = try g.leafF32(cg_data[0..], &.{1}, false);
    const cu = try g.leafF32(cu_data[0..], &.{1}, false);
    const csw = try g.swiglu(cg, cu, .{ .clamp_limit = 1.5 });
    try expectSliceClose(try g.outputF32(csw), &.{1.8395413}, 1e-5);

    // gather/index
    const gx_data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const gx = try g.leafF32(gx_data[0..], &.{ 3, 2 }, false);
    const rows = try g.gatherRows(gx, &.{ 2, 0 });
    try expectSliceClose(try g.outputF32(rows), &.{ 5, 6, 1, 2 }, 0);
    const axis1 = try g.gatherAxis(gx, 1, &.{ 1, 1 });
    try expectSliceClose(try g.outputF32(axis1), &.{ 2, 2, 4, 4, 6, 6 }, 0);
    const flat = try g.gatherFlat(gx, &.{ 4, 0, 4 });
    try expectSliceClose(try g.outputF32(flat), &.{ 5, 1, 5 }, 0);

    // conv1d depthwise causal rank-2 known value: y[t] = 2*x[t-1] + 3*x[t]
    const cx_data = [_]f32{ 1, 2, 3 };
    const cw_data = [_]f32{ 2, 3 };
    const cx = try g.leafF32(cx_data[0..], &.{ 3, 1 }, false);
    const cw = try g.leafF32(cw_data[0..], &.{ 1, 1, 2 }, false);
    const cy = try g.conv1d(cx, cw, null, .{ .groups = 1, .pad_left = 1 });
    try expectSliceClose(try g.outputF32(cy), &.{ 3, 8, 13 }, 1e-6);

    // KL loss matches qad_v6 known value.
    const s_logits = [_]f32{ 1.0, 0.5, -1.0, 2.0, 0.0 };
    const t_logits = [_]f32{ 0.5, 1.0, 0.0, 1.5, -0.2 };
    const s_leaf = try g.leafF32(s_logits[0..], &.{ 1, 5 }, false);
    const t_leaf = try g.leafF32(t_logits[0..], &.{ 1, 5 }, false);
    const kl = try g.klLoss(s_leaf, t_leaf, 1, 1, 5, -100.0);
    try expectClose(try g.scalarValue(kl), 0.125704631, 1e-5);
}

test "numeric gradients: matmul add mul scale transpose" {
    const allocator = testing.allocator;

    {
        var a = [_]f32{ 0.5, -1.2, 0.3, 1.1, 0.2, -0.7 };
        var b = [_]f32{ 0.4, 0.8, -0.5, 0.1, 0.9, -0.3, 0.2, 0.6, -0.7, 0.5, 1.0, -0.4 };
        const sa = [_]usize{ 2, 3 };
        const sb = [_]usize{ 3, 4 };
        var inputs = [_]GradInput{
            .{ .data = a[0..], .shape = sa[0..] },
            .{ .data = b[0..], .shape = sb[0..] },
        };
        var ctx = TestCtx{ .op = .matmul };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var at = [_]f32{ 0.5, -1.2, 0.3, 1.1, 0.2, -0.7 };
        var bt = [_]f32{ 0.4, 0.9, -0.7, 0.8, -0.3, 0.5, -0.5, 0.2, 1.0, 0.1, 0.6, -0.4 };
        const sat = [_]usize{ 3, 2 };
        const sbt = [_]usize{ 4, 3 };
        var inputs = [_]GradInput{
            .{ .data = at[0..], .shape = sat[0..] },
            .{ .data = bt[0..], .shape = sbt[0..] },
        };
        var ctx = TestCtx{ .op = .matmul, .matmul_opts = .{ .transpose_a = true, .transpose_b = true } };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var a = [_]f32{ 0.7, -0.4, 1.2, -0.9, 0.3, 0.5 };
        var b = [_]f32{ 0.2, -0.8, 0.6, 1.1, -0.5, 0.9 };
        const shape = [_]usize{ 2, 3 };
        var inputs = [_]GradInput{
            .{ .data = a[0..], .shape = shape[0..] },
            .{ .data = b[0..], .shape = shape[0..] },
        };
        var ctx = TestCtx{ .op = .add };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var a = [_]f32{ 0.7, -0.4 };
        var b = [_]f32{ 0.2, -0.8, 0.6 };
        const sa = [_]usize{ 2, 1 };
        const sb = [_]usize{ 1, 3 };
        var inputs = [_]GradInput{
            .{ .data = a[0..], .shape = sa[0..] },
            .{ .data = b[0..], .shape = sb[0..] },
        };
        var ctx = TestCtx{ .op = .add };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var a = [_]f32{ 0.7, -0.4, 1.2, -0.9, 0.3, 0.5 };
        var b = [_]f32{ 0.2, -0.8, 0.6 };
        const sa = [_]usize{ 2, 3 };
        const sb = [_]usize{3};
        var inputs = [_]GradInput{
            .{ .data = a[0..], .shape = sa[0..] },
            .{ .data = b[0..], .shape = sb[0..] },
        };
        var ctx = TestCtx{ .op = .mul };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var a = [_]f32{ 0.7, -0.4, 1.2, -0.9, 0.3, 0.5 };
        var b = [_]f32{ 1.3, -0.6 };
        const sa = [_]usize{ 2, 3 };
        const sb = [_]usize{ 2, 1 };
        var inputs = [_]GradInput{
            .{ .data = a[0..], .shape = sa[0..] },
            .{ .data = b[0..], .shape = sb[0..] },
        };
        var ctx = TestCtx{ .op = .mul };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var a = [_]f32{ 0.7, -0.4 };
        var b = [_]f32{ 1.3, -0.6, 0.8, 0.2 };
        const sa = [_]usize{ 2, 1 };
        const sb = [_]usize{ 1, 4 };
        var inputs = [_]GradInput{
            .{ .data = a[0..], .shape = sa[0..] },
            .{ .data = b[0..], .shape = sb[0..] },
        };
        var ctx = TestCtx{ .op = .add };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var x = [_]f32{ 0.5, -1.5, 2.0, -0.25 };
        const sx = [_]usize{4};
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = sx[0..] }};
        var ctx = TestCtx{ .op = .scale, .scale_factor = -1.25 };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var x = [_]f32{ 0.5, -1.5, 2.0, -0.25, 0.8, 0.1, -0.7, 1.2 };
        const sx = [_]usize{ 2, 2, 2 };
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = sx[0..] }};
        var ctx = TestCtx{ .op = .transpose };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
}

test "numeric gradients: softmax log_softmax" {
    const allocator = testing.allocator;
    {
        var x = [_]f32{ 0.5, 1.7, -0.3, 2.1, -1.2, 0.4 };
        const shape = [_]usize{ 2, 3 };
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = shape[0..] }};
        var ctx = TestCtx{ .op = .softmax };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var x = [_]f32{ 0.5, 1.7, -0.3, 2.1, -1.2, 0.4 };
        const shape = [_]usize{ 2, 3 };
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = shape[0..] }};
        var ctx = TestCtx{ .op = .softmax_axis, .axis = 0 };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var x = [_]f32{ 1, 2, 3, 0, -1, 1 };
        const shape = [_]usize{ 2, 3 };
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = shape[0..] }};
        var ctx = TestCtx{ .op = .log_softmax_clamped, .clamp_min = -1.0 };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var x = [_]f32{ 1, 2, 3, 0, -1, 1 };
        const shape = [_]usize{ 2, 3 };
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = shape[0..] }};
        var ctx = TestCtx{ .op = .log_softmax };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var x = [_]f32{ 0.5, 1.7, -0.3, 2.1, -1.2, 0.4, 0.9, -0.8, 0.2, -1.5, 1.1, 0.6 };
        const shape = [_]usize{ 2, 3, 2 };
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = shape[0..] }};
        var ctx = TestCtx{ .op = .softmax_axis, .axis = 1 };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
}

test "numeric gradients: norms and activations" {
    const allocator = testing.allocator;
    {
        var x = [_]f32{ 1.0, -0.5, 0.25, 2.0, 0.75, -1.5, 0.3, 0.9 };
        var w = [_]f32{ 1.2, 0.8, -0.6, 1.5 };
        const sx = [_]usize{ 2, 4 };
        const sw = [_]usize{4};
        var inputs = [_]GradInput{
            .{ .data = x[0..], .shape = sx[0..] },
            .{ .data = w[0..], .shape = sw[0..] },
        };
        var ctx = TestCtx{ .op = .rms_norm, .has_weight = true, .eps = 1e-4 };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var x = [_]f32{ 1.0, -0.5, 0.25, 2.0, 0.75, -1.5, 0.3, 0.9 };
        const sx = [_]usize{ 2, 4 };
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = sx[0..] }};
        var ctx = TestCtx{ .op = .rms_norm, .has_weight = false, .eps = 1e-4 };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var x = [_]f32{ 1.0, -0.5, 0.25, 2.0, 0.75, -1.5, 0.3, 0.9 };
        var w = [_]f32{ 1.2, 0.8, -0.6, 1.5 };
        var b = [_]f32{ 0.1, -0.2, 0.3, -0.4 };
        const sx = [_]usize{ 2, 4 };
        const sw = [_]usize{4};
        var inputs = [_]GradInput{
            .{ .data = x[0..], .shape = sx[0..] },
            .{ .data = w[0..], .shape = sw[0..] },
            .{ .data = b[0..], .shape = sw[0..] },
        };
        var ctx = TestCtx{ .op = .layer_norm, .has_weight = true, .has_bias = true, .eps = 1e-4 };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var x = [_]f32{ 1.0, -0.5, 0.25, 2.0, 0.75, -1.5, 0.3, 0.9 };
        const sx = [_]usize{ 2, 4 };
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = sx[0..] }};
        var ctx = TestCtx{ .op = .layer_norm, .has_weight = false, .has_bias = false, .eps = 1e-4 };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var x = [_]f32{ -2.0, -0.75, 0.0, 0.6, 1.3, 3.0 };
        const sx = [_]usize{6};
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = sx[0..] }};
        var ctx = TestCtx{ .op = .silu };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var gate = [_]f32{ 0.5, -1.2, 2.4, 0.0 };
        var up = [_]f32{ 1.1, -0.3, 0.7, 2.0 };
        const s = [_]usize{4};
        var inputs = [_]GradInput{
            .{ .data = gate[0..], .shape = s[0..] },
            .{ .data = up[0..], .shape = s[0..] },
        };
        var ctx = TestCtx{ .op = .swiglu };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var gate = [_]f32{ 3.2, 0.5, -1.0, 1.5 };
        var up = [_]f32{ 2.5, 1.0, -2.5, -0.3 };
        const s = [_]usize{4};
        var inputs = [_]GradInput{
            .{ .data = gate[0..], .shape = s[0..] },
            .{ .data = up[0..], .shape = s[0..] },
        };
        var ctx = TestCtx{ .op = .swiglu, .swiglu_opts = .{ .clamp_limit = 2.0 } };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
}

test "numeric gradients: gather and conv1d" {
    const allocator = testing.allocator;
    {
        var x = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        const sx = [_]usize{ 4, 3 };
        const idx = [_]u32{ 2, 0, 2 };
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = sx[0..] }};
        var ctx = TestCtx{ .op = .gather_axis, .axis = 0, .indices = idx[0..] };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var x = [_]f32{ 1, 2, 3, 4, 5, 6 };
        const sx = [_]usize{ 2, 3 };
        const idx = [_]u32{ 2, 0 };
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = sx[0..] }};
        var ctx = TestCtx{ .op = .gather_axis, .axis = 1, .indices = idx[0..] };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var x = [_]f32{ 1, 2, 3, 4, 5, 6 };
        const sx = [_]usize{ 2, 3 };
        const idx = [_]u32{ 5, 1, 5, 0 };
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = sx[0..] }};
        var ctx = TestCtx{ .op = .gather_flat, .indices = idx[0..] };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var x = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        const sx = [_]usize{ 3, 2, 2 };
        const idx = [_]u32{ 1, 0 };
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = sx[0..] }};
        var ctx = TestCtx{ .op = .gather_axis, .axis = 1, .indices = idx[0..] };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var x = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        const sx = [_]usize{ 4, 3 };
        const idx = [_]u32{ 2, 0, 2 };
        var inputs = [_]GradInput{.{ .data = x[0..], .shape = sx[0..] }};
        var ctx = TestCtx{ .op = .gather_rows, .indices = idx[0..] };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        // depthwise causal short conv, rank-2 [length, channels]
        var x = [_]f32{ 0.5, -1.0, 1.2, 0.3, -0.7, 2.0, 0.4, -0.8 };
        var w = [_]f32{ 0.6, -0.4, 0.9, -0.2, 0.5, 0.3 };
        var bias = [_]f32{ 0.1, -0.25 };
        const sx = [_]usize{ 4, 2 };
        const sw = [_]usize{ 2, 1, 3 };
        const sb = [_]usize{2};
        var inputs = [_]GradInput{
            .{ .data = x[0..], .shape = sx[0..] },
            .{ .data = w[0..], .shape = sw[0..] },
            .{ .data = bias[0..], .shape = sb[0..] },
        };
        var ctx = TestCtx{
            .op = .conv1d,
            .has_bias = true,
            .conv_opts = .{ .groups = 2, .pad_left = 2, .pad_right = 0, .stride = 1, .dilation = 1 },
        };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        // batched, grouped=1, stride=2, dilation=2, asymmetric padding
        var x = [_]f32{
            0.5,  -1.0, 1.2,  0.3,  -0.7, 2.0,  0.4, -0.8, 1.1,  0.2,
            -0.3, 0.9,  -0.6, 0.7,  1.0,  -1.2, 0.1, 0.6,  -0.5, 0.8,
        };
        var w = [_]f32{
            0.2,  0.5,  -0.3, 0.7,  -0.1, 0.4,
            -0.6, 0.3,  0.8,  -0.2, 0.9,  -0.5,
            0.4,  -0.7, 0.1,  0.6,  -0.8, 0.2,
        };
        var bias = [_]f32{ 0.05, -0.15, 0.25 };
        const sx = [_]usize{ 2, 5, 2 };
        const sw = [_]usize{ 3, 2, 3 };
        const sb = [_]usize{3};
        var inputs = [_]GradInput{
            .{ .data = x[0..], .shape = sx[0..] },
            .{ .data = w[0..], .shape = sw[0..] },
            .{ .data = bias[0..], .shape = sb[0..] },
        };
        var ctx = TestCtx{
            .op = .conv1d,
            .has_bias = true,
            .conv_opts = .{ .groups = 1, .pad_left = 1, .pad_right = 2, .stride = 2, .dilation = 2 },
        };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        // no-bias depthwise path
        var x = [_]f32{ 0.5, -1.0, 1.2, 0.3, -0.7, 2.0, 0.4, -0.8 };
        var w = [_]f32{ 0.6, -0.4, 0.9, -0.2, 0.5, 0.3 };
        const sx = [_]usize{ 4, 2 };
        const sw = [_]usize{ 2, 1, 3 };
        var inputs = [_]GradInput{
            .{ .data = x[0..], .shape = sx[0..] },
            .{ .data = w[0..], .shape = sw[0..] },
        };
        var ctx = TestCtx{
            .op = .conv1d,
            .has_bias = false,
            .conv_opts = .{ .groups = 2, .pad_left = 2, .pad_right = 0, .stride = 1, .dilation = 1 },
        };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
}

test "numeric gradients: KL loss" {
    const allocator = testing.allocator;
    {
        var student_logp = [_]f32{
            -1.2, -0.5, -2.0, -0.8, -1.7, -0.3,
            -2.1, -0.9, -1.1, -0.4, -1.5, -0.7,
        };
        var teacher_logp = [_]f32{
            -0.7, -1.0, -1.6, -0.2, -2.0, -0.5,
            -1.3, -0.8, -1.4, -0.9, -1.1, -1.2,
        };
        const shape = [_]usize{ 2, 2, 3 };
        var inputs = [_]GradInput{
            .{ .data = student_logp[0..], .shape = shape[0..] },
            .{ .data = teacher_logp[0..], .shape = shape[0..] },
        };
        var ctx = TestCtx{ .op = .kl_div, .batch = 2, .seq = 2, .vocab = 3 };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
    {
        var student_logits = [_]f32{
            1.0, 0.3, -0.5, 0.1, 0.8, -0.2,
            -0.4, 0.6, 0.2, 1.2, -0.7, 0.5,
        };
        var teacher_logits = [_]f32{
            2.0, 0.5, -1.0, -0.5, 1.5, 0.0,
            0.0, 1.0, -0.3, 2.5, -1.0, 0.8,
        };
        const shape = [_]usize{ 2, 2, 3 };
        var inputs = [_]GradInput{
            .{ .data = student_logits[0..], .shape = shape[0..] },
            .{ .data = teacher_logits[0..], .shape = shape[0..] },
        };
        var ctx = TestCtx{ .op = .kl_loss, .batch = 2, .seq = 2, .vocab = 3, .clamp_min = -100.0 };
        try checkFiniteDiffGradients(allocator, inputs[0..], &ctx);
    }
}

test "adamw updater known values bounds kinds schedule clip" {
    const allocator = testing.allocator;
    {
        var p = [_]f32{ 1.0, -0.5, 0.25 };
        var grad = [_]f32{ 0.1, -0.2, 0.05 };
        var opt = try AdamW.init(allocator, &.{.{
            .name = "row_scale",
            .kind = .row_scale,
            .data = p[0..],
            .grad = grad[0..],
            .lr = 5e-4,
        }}, .{});
        defer opt.deinit();
        const expected_lrs = [_]f32{ 0.0005, 0.000434099026, 0.000275, 0.000115900974 };
        const expected_p = [_][3]f32{
            .{ 0.999499977, -0.499500006, 0.249500006 },
            .{ 0.999065876, -0.499065906, 0.249065906 },
            .{ 0.99879086, -0.49879092, 0.248790905 },
            .{ 0.998674989, -0.498675019, 0.248675004 },
        };
        for (0..4) |st| {
            opt.setCosineLrs(st, 4, 5e-5);
            try expectClose(opt.params[0].lr, expected_lrs[st], 1e-7);
            opt.step();
            try expectSliceClose(p[0..], expected_p[st][0..], 1e-6);
        }
    }
    {
        var rs = [_]f32{ 0.6, 1.9 };
        var rs_grad = [_]f32{ 100.0, -100.0 };
        var lut = [_]f32{ 1.0, 5.0, -2.0 };
        var lut_grad = [_]f32{ -100.0, 100.0, 100.0 };
        const lut_min = [_]f32{ 0.0, 1.0, -1.0 };
        const lut_max = [_]f32{ 2.0, 3.0, 0.0 };
        var opt = try AdamW.init(allocator, &.{
            .{
                .name = "row_scale",
                .kind = .row_scale,
                .data = rs[0..],
                .grad = rs_grad[0..],
                .lr = 0.1,
                .min_value = QAD_SCALE_MIN,
                .max_value = QAD_SCALE_MAX,
            },
            .{
                .name = "lut",
                .kind = .lut,
                .data = lut[0..],
                .grad = lut_grad[0..],
                .lr = 0.5,
                .min_values = lut_min[0..],
                .max_values = lut_max[0..],
            },
        }, .{});
        defer opt.deinit();
        opt.step();
        for (rs) |v| {
            try testing.expect(v >= QAD_SCALE_MIN and v <= QAD_SCALE_MAX);
        }
        for (0..3) |i| {
            try testing.expect(lut[i] >= lut_min[i] and lut[i] <= lut_max[i]);
        }
    }
    {
        var p = [_]f32{1.0};
        var g = [_]f32{100.0};
        var opt = try AdamW.init(allocator, &.{.{
            .data = p[0..],
            .grad = g[0..],
            .lr = 0.1,
        }}, .{});
        defer opt.deinit();
        const total = opt.clipGradNorm(1.0);
        try expectClose(total, 100.0, 1e-3);
        try expectClose(g[0], 1.0, 1e-5);
    }
    {
        var p = [_]f32{1.0};
        var g = [_]f32{0.0};
        var opt = try AdamW.init(allocator, &.{.{
            .data = p[0..],
            .grad = g[0..],
            .lr = 0.5,
        }}, .{ .weight_decay = 0.1 });
        defer opt.deinit();
        opt.step();
        try expectClose(p[0], 0.95, 1e-6);
    }
    {
        var p = [_]f32{1.0};
        var g = [_]f32{0.0};
        const bad_spec = ParamSpec{
            .data = p[0..],
            .grad = g[0..],
            .lr = 0.1,
            .min_value = 2.0,
            .max_value = 1.0,
        };
        try testing.expectError(error.InvalidBounds, AdamW.init(allocator, &.{bad_spec}, .{}));
    }
}

test "end-to-end tiny KL QAD row scale update lowers loss" {
    const allocator = testing.allocator;
    const base_logits = [_]f32{ 1.0, 0.3, -0.5, 0.0, 0.1, 0.8, -0.2, 1.2 };
    const teacher = [_]f32{ 2.0, 0.5, -1.0, 0.0, -0.5, 1.5, 0.0, 2.5 };
    const logit_shape = [_]usize{ 2, 4 };
    const scale_shape = [_]usize{ 2, 1 };
    var scale = [_]f32{ 0.7, 0.8 };
    var grad = [_]f32{ 0.0, 0.0 };
    var opt = try AdamW.init(allocator, &.{.{
        .name = "row_scale",
        .kind = .row_scale,
        .data = scale[0..],
        .grad = grad[0..],
        .lr = 0.05,
        .min_value = QAD_SCALE_MIN,
        .max_value = QAD_SCALE_MAX,
    }}, .{});
    defer opt.deinit();

    var initial_loss: ?f32 = null;
    var loss_after_first: ?f32 = null;
    var final_loss: f32 = 0.0;
    for (0..8) |_| {
        var g = Graph.init(allocator);
        defer g.deinit();
        const base_node = try g.leafF32(base_logits[0..], logit_shape[0..], false);
        const teacher_node = try g.leafF32(teacher[0..], logit_shape[0..], false);
        const scale_node = try g.leafF32(scale[0..], scale_shape[0..], true);
        const logits = try g.mul(base_node, scale_node);
        const loss = try g.klLoss(logits, teacher_node, 1, 2, 4, -100.0);
        const loss_val = try g.scalarValue(loss);
        if (initial_loss == null) initial_loss = loss_val;
        opt.zeroGrad();
        try g.backward(loss);
        try g.accumulateGradInto(scale_node, opt.params[0].grad);
        opt.step();

        var g2 = Graph.init(allocator);
        defer g2.deinit();
        const base_node2 = try g2.leafF32(base_logits[0..], logit_shape[0..], false);
        const teacher_node2 = try g2.leafF32(teacher[0..], logit_shape[0..], false);
        const scale_node2 = try g2.leafF32(scale[0..], scale_shape[0..], false);
        const logits2 = try g2.mul(base_node2, scale_node2);
        const loss2 = try g2.klLoss(logits2, teacher_node2, 1, 2, 4, -100.0);
        const loss_val2 = try g2.scalarValue(loss2);
        if (loss_after_first == null) loss_after_first = loss_val2;
        final_loss = loss_val2;
    }
    try testing.expect(initial_loss != null);
    try testing.expect(loss_after_first != null);
    try testing.expect(initial_loss.? > 0.0);
    try testing.expect(final_loss < initial_loss.?);
    try testing.expect(loss_after_first.? < initial_loss.?);
    try testing.expect(std.math.isFinite(final_loss));
}

test "gradient accumulation fanout repeated backward and zeroGrad" {
    const allocator = testing.allocator;
    var g = Graph.init(allocator);
    defer g.deinit();
    var x_data = [_]f32{ 1, 2, 3 };
    const shape = [_]usize{3};
    const x = try g.leafF32(x_data[0..], shape[0..], true);
    const x_sq = try g.mul(x, x);
    const scaled = try g.scale(x, 2.0);
    const y = try g.add(x_sq, scaled);
    const seed = [_]f32{ 1, 1, 1 };
    try g.backwardWithGrad(y, seed[0..]);
    try expectSliceClose(g.gradSlice(x).?, &.{ 4, 6, 8 }, 1e-6);
    // A second backward pass adds to leaf gradients rather than replacing or
    // re-propagating stale intermediate gradients.
    try g.backwardWithGrad(y, seed[0..]);
    try expectSliceClose(g.gradSlice(x).?, &.{ 8, 12, 16 }, 1e-6);
    g.zeroGrad();
    try expectSliceClose(g.gradSlice(x).?, &.{ 0, 0, 0 }, 0);
    try g.backwardWithGrad(y, seed[0..]);
    var dst = [_]f32{ 10, 20, 30 };
    try g.accumulateGradInto(x, dst[0..]);
    try expectSliceClose(dst[0..], &.{ 14, 26, 38 }, 1e-6);
}

test "f16 and strided tensor views flow through graph forward backward" {
    const allocator = testing.allocator;
    {
        var g = Graph.init(allocator);
        defer g.deinit();
        const x16 = [_]f16{ 1, 2, 3, 4, 5, 6 };
        const shape23 = [_]usize{ 2, 3 };
        const x_node = try g.leafF16(x16[0..], shape23[0..], true);
        const y = try g.scale(x_node, 2.0);
        try expectSliceClose(try g.outputF32(y), &.{ 2, 4, 6, 8, 10, 12 }, 1e-6);
        const seed = [_]f32{ 1, 0.5, -1, 0.25, 2, -0.5 };
        try g.backwardWithGrad(y, seed[0..]);
        const gx = g.gradSlice(x_node).?;
        for (seed, 0..) |s, i| try expectClose(gx[i], s * 2.0, 1e-6);
        g.zeroGrad();
        try expectClose(g.gradSlice(x_node).?[0], 0.0, 0);
    }
    {
        var g = Graph.init(allocator);
        defer g.deinit();
        const storage = [_]f32{ 1, 2, 3, 4, 5, 6 };
        const view_shape = [_]usize{ 3, 2 };
        const view_strides = [_]isize{ 1, 3 };
        const view = Tensor{
            .storage = .{ .f32 = storage[0..] },
            .shape = view_shape[0..],
            .strides = view_strides[0..],
        };
        const view_node = try g.addLeafTensor(view, true);
        const transposed = try g.transpose(view_node);
        try expectSliceClose(try g.outputF32(transposed), &.{ 1, 2, 3, 4, 5, 6 }, 0);
        const seed = [_]f32{ 1, 2, 3, 4, 5, 6 };
        try g.backwardWithGrad(transposed, seed[0..]);
        try expectSliceClose(g.gradSlice(view_node).?, &.{ 1, 4, 2, 5, 3, 6 }, 0);
        // Non-contiguous leaf also works as a matmul input.
        const other = [_]f32{ 1, 0, 0, 1 };
        const other_node = try g.leafF32(other[0..], &.{ 2, 2 }, false);
        const mm = try g.matmul(view_node, other_node, .{});
        try expectSliceClose(try g.outputF32(mm), &.{ 1, 4, 2, 5, 3, 6 }, 0);
    }
}
