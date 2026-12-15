const std = @import("std");
const linux = std.os.linux;

pub fn nowNs() i128 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
}

pub const FutexMutex = struct {
    state: std.atomic.Value(u32) = .init(0),

    pub fn lock(self: *FutexMutex) void {
        if (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return;
        while (true) {
            if (self.state.swap(2, .acquire) == 0) return;
            _ = linux.futex_4arg(&self.state.raw, .{ .cmd = .WAIT, .private = true }, 2, null);
        }
    }

    pub fn unlock(self: *FutexMutex) void {
        if (self.state.swap(0, .release) == 2) {
            _ = linux.futex_3arg(&self.state.raw, .{ .cmd = .WAKE, .private = true }, 1);
        }
    }
};

pub const LockedAllocator = struct {
    child: std.mem.Allocator,
    mu: FutexMutex = .{},

    const vtable: std.mem.Allocator.VTable = .{
        .alloc = alloc,
        .resize = resize,
        .remap = remap,
        .free = free,
    };

    pub fn allocator(self: *LockedAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    fn fromCtx(ctx: *anyopaque) *LockedAllocator {
        return @ptrCast(@alignCast(ctx));
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.child.vtable.alloc(self.child.ptr, len, alignment, ret_addr);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.child.vtable.resize(self.child.ptr, memory, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.child.vtable.remap(self.child.ptr, memory, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        self.child.vtable.free(self.child.ptr, memory, alignment, ret_addr);
    }
};

pub fn f16BitsToF32(b: u16) f32 {
    return @floatCast(@as(f16, @bitCast(b)));
}

pub fn f16BitsToF64(b: u16) f64 {
    return @floatCast(@as(f16, @bitCast(b)));
}

pub fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn bf16BitsToF64(b: u16) f64 {
    return @floatCast(bf16BitsToF32(b));
}

pub fn bf16BitsToF16Bits(b: u16) u16 {
    return @bitCast(@as(f16, @floatCast(bf16BitsToF32(b))));
}

pub fn bf16BytesToF16(allocator: std.mem.Allocator, src_bytes: []const u8) ![]u16 {
    if ((src_bytes.len & 1) != 0) return error.LengthMismatch;
    const n = src_bytes.len / 2;
    const out = try allocator.alloc(u16, n);
    for (0..n) |i| {
        const b = std.mem.readInt(u16, src_bytes[i * 2 ..][0..2], .little);
        out[i] = bf16BitsToF16Bits(b);
    }
    return out;
}

pub fn cosineSimilarityF32(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const fx: f64 = @floatCast(x);
        const fy: f64 = @floatCast(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return if (denom > 0.0) (dot / denom) else 0.0;
}

pub fn cosineSimilarityBf16(a: []const u16, b: []const u16) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |xb, yb| {
        const fx: f64 = bf16BitsToF64(xb);
        const fy: f64 = bf16BitsToF64(yb);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return if (denom > 0.0) (dot / denom) else 0.0;
}

pub fn rankInLogits(logits: []const f32, tok: u32) usize {
    if (tok >= logits.len) return logits.len + 1;
    const tv = logits[tok];
    var rank: usize = 1;
    for (logits) |v| {
        if (v > tv) rank += 1;
    }
    return rank;
}

pub fn alignUp(val: usize, alignment: usize) usize {
    return std.mem.alignForward(usize, val, alignment);
}

pub fn alignUpU64(val: u64, alignment: u64) u64 {
    return std.mem.alignForward(u64, val, alignment);
}

pub fn writeAllFd(fd: linux.fd_t, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const w = linux.write(fd, data[off..].ptr, data.len - off);
        const err = linux.errno(w);
        if (err != .SUCCESS) {
            if (err == .INTR or err == .AGAIN) continue;
            return error.WriteFailed;
        }
        if (w == 0) return error.WriteFailed;
        off += w;
    }
}

pub fn readExactFd(fd: linux.fd_t, dst: []u8) !void {
    var got: usize = 0;
    while (got < dst.len) {
        const rc = linux.read(fd, dst[got..].ptr, dst.len - got);
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) return error.ReadFailed;
        if (rc == 0) return error.UnexpectedEof;
        got += rc;
    }
}

var tmp_dir_seq_counter: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

pub fn createPrivateTmpDir(allocator: std.mem.Allocator, prefix: []const u8) ![]u8 {
    const pid: u32 = @intCast(linux.getpid());
    for (0..256) |_| {
        const seq = tmp_dir_seq_counter.fetchAdd(1, .monotonic);
        const dir_z = try std.fmt.allocPrintSentinel(allocator, "{s}_{d}_{d}", .{ prefix, pid, seq }, 0);
        const rc = linux.mkdir(dir_z.ptr, 0o700);
        const err = linux.errno(rc);
        if (err == .SUCCESS) {
            const out_dir = allocator.dupe(u8, dir_z) catch |e| {
                _ = linux.rmdir(dir_z.ptr);
                allocator.free(dir_z);
                return e;
            };
            allocator.free(dir_z);
            return out_dir;
        }
        allocator.free(dir_z);
        if (err != .EXIST) return error.MkdirFailed;
    }
    return error.TooManyTmpRetries;
}

pub fn preadExactFd(fd: linux.fd_t, dst: []u8, offset: u64) !void {
    var off: usize = 0;
    while (off < dst.len) {
        const rc = linux.pread(fd, dst[off..].ptr, dst.len - off, @intCast(offset + off));
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) return error.ReadFailed;
        const n: usize = rc;
        if (n == 0) return error.UnexpectedEof;
        off += n;
    }
}

pub fn pwriteExactFd(fd: linux.fd_t, src: []const u8, offset: u64) !void {
    var off: usize = 0;
    while (off < src.len) {
        const rc = linux.pwrite(fd, src[off..].ptr, src.len - off, @intCast(offset + off));
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) return error.WriteFailed;
        const n: usize = rc;
        if (n == 0) return error.WriteFailed;
        off += n;
    }
}

pub fn readFileMalloc(allocator: std.mem.Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    const path_z = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(path_z);
    @memcpy(path_z, path);

    const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(open_rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(open_rc);
    defer _ = linux.close(fd);

    const size_rc = linux.lseek(fd, 0, linux.SEEK.END);
    if (linux.errno(size_rc) != .SUCCESS) return error.SeekFailed;
    const file_size: usize = @intCast(size_rc);
    if (file_size > max_bytes) return error.FileTooBig;

    const out = try allocator.alloc(u8, file_size);
    errdefer allocator.free(out);
    try preadExactFd(fd, out, 0);
    return out;
}

pub fn roundF16(v: f64) f64 {
    const h: f16 = @floatCast(v);
    return @floatCast(h);
}

pub fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

pub fn roundF16F32(v: f32) f32 {
    const h: f16 = @floatCast(v);
    return @floatCast(h);
}

pub fn f64ToF16Bits(v: f64) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

pub const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
pub const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
pub const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;

pub fn splitmix64Mix(z_in: u64) u64 {
    var v = z_in;
    v = (v ^ (v >> 30)) *% SPLITMIX_M1;
    v = (v ^ (v >> 27)) *% SPLITMIX_M2;
    return v ^ (v >> 31);
}

pub fn splitmix64(v_in: u64) u64 {
    return splitmix64Mix(v_in +% SPLITMIX_GAMMA);
}

pub fn argmaxF32(logits: []const f32) u32 {
    var best_v: f32 = -std.math.inf(f32);
    var best_i: u32 = 0;
    for (logits, 0..) |v, idx| {
        if (!std.math.isNan(v) and v > best_v) {
            best_v = v;
            best_i = @intCast(idx);
        }
    }
    return best_i;
}

pub const ErrorStats = struct {
    max_abs: f64,
    rel_l2: f64,
    ref_max_abs: f64 = 0.0,

    pub fn exceedsRel(self: ErrorStats, max_rel: f64) bool {
        return !(self.rel_l2 <= max_rel) or !std.math.isFinite(self.max_abs);
    }

    pub fn exceedsAbs(self: ErrorStats, max_abs_tol: f64) bool {
        return !(self.max_abs <= max_abs_tol) or !std.math.isFinite(self.rel_l2);
    }
};

fn compareWithConv(
    comptime TGot: type,
    comptime TRef: type,
    got: []const TGot,
    ref: []const TRef,
    comptime toF64Got: fn (TGot) f64,
    comptime toF64Ref: fn (TRef) f64,
) ErrorStats {
    var max_err: f64 = 0.0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var ref_max: f64 = 0.0;
    for (got, ref) |gv, rv| {
        const g = toF64Got(gv);
        const r = toF64Ref(rv);
        const d = @abs(g - r);
        if (d > max_err) max_err = d;
        if (@abs(r) > ref_max) ref_max = @abs(r);
        diff_sq += d * d;
        ref_sq += r * r;
    }
    return .{
        .max_abs = max_err,
        .rel_l2 = if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else @sqrt(diff_sq),
        .ref_max_abs = ref_max,
    };
}

fn idF64(v: f64) f64 {
    return v;
}

fn f32ToF64(v: f32) f64 {
    return @floatCast(v);
}

pub fn compareF32(got: []const f32, ref: []const f32) ErrorStats {
    return compareWithConv(f32, f32, got, ref, f32ToF64, f32ToF64);
}

pub fn compareF16(got: []const u16, ref: []const u16) ErrorStats {
    return compareWithConv(u16, u16, got, ref, f16BitsToF64, f16BitsToF64);
}

pub fn compareBf16(got: []const u16, ref: []const u16) ErrorStats {
    return compareWithConv(u16, u16, got, ref, bf16BitsToF64, bf16BitsToF64);
}

pub fn compareF16VsF64(got: []const u16, ref: []const f64) ErrorStats {
    return compareWithConv(u16, f64, got, ref, f16BitsToF64, idF64);
}

pub fn compareF32VsF64(got: []const f32, ref: []const f64) ErrorStats {
    return compareWithConv(f32, f64, got, ref, f32ToF64, idF64);
}

/// Deterministic xorshift32 for synthetic test data.
pub fn xs32(state: *u32) u32 {
    var s = state.*;
    if (s == 0) s = 1;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    state.* = s;
    return s;
}

pub fn fillDetF16(buf: []u16, seed: u32, scale: f64) void {
    var s = seed;
    for (buf) |*v| {
        const r = @as(i32, @intCast(xs32(&s) % 199)) - 99;
        v.* = @bitCast(@as(f16, @floatCast(@as(f64, @floatFromInt(r)) * scale)));
    }
}

pub fn fillSmallF16(buf: []u16, seed: u32, bias: f64, scale: f64) void {
    var s = seed;
    for (buf) |*v| {
        const r = @as(i32, @intCast(xs32(&s) % 101)) - 50;
        v.* = @bitCast(@as(f16, @floatCast(bias + @as(f64, @floatFromInt(r)) * scale)));
    }
}

test "common error stats, splitmix64, and argmaxF32" {
    const a = [_]f32{ 1.0, 2.0, -3.5 };
    const b = [_]f32{ 1.0, 2.5, -3.5 };
    const st = compareF32(&a, &b);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), st.max_abs, 1e-12);
    try std.testing.expectEqual(@as(u32, 1), argmaxF32(&b));
    const h = f64ToF16Bits(1.5);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), f16BitsToF64(h), 1e-6);
    try std.testing.expect(splitmix64(0) != splitmix64(1));
}

test "LockedAllocator serializes multi-threaded allocations without leaks" {
    var locked = LockedAllocator{ .child = std.testing.allocator };
    const ts_alloc = locked.allocator();
    const Worker = struct {
        fn run(a: std.mem.Allocator) void {
            for (0..64) |i| {
                const buf = a.alloc(u8, 64 + (i % 13) * 16) catch unreachable;
                @memset(buf, @intCast(i & 0xff));
                a.free(buf);
            }
        }
    };
    var thrs: [4]std.Thread = undefined;
    for (0..thrs.len) |i| {
        thrs[i] = try std.Thread.spawn(.{}, Worker.run, .{ts_alloc});
    }
    for (thrs) |t| t.join();
}
