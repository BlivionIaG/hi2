const std = @import("std");
const builtin = @import("builtin");

const is_linux = builtin.os.tag == .linux;
const SPIN_WAIT_NS: i128 = 200_000;

fn monotonicNs() i128 {
    if (comptime is_linux) {
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
    } else {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
        return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
    }
}

const FallbackSync = if (is_linux) struct {} else struct {
    mutex: std.Io.Mutex = .init,
    cv_work: std.Io.Condition = .init,
    cv_done: std.Io.Condition = .init,
};

/// Persistent thread pool with lock-free generation wakeup, bounded spin-wait before futex sleep,
/// dynamic `fetchAdd` work-stealing (`parallelFor`), and zero-atomic static partitioning (`parallelForStatic`).
pub const ThreadPool = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    num_threads: usize,
    workers: []std.Thread,
    submit_mutex: std.Io.Mutex = .init,
    fallback: FallbackSync = .{},

    // Cache line 1: dispatch generation & sleep/stop state
    generation: std.atomic.Value(u64) align(64) = .init(0),
    stop: std.atomic.Value(u32) = .init(0),
    wake_seq: std.atomic.Value(u32) = .init(0),
    sleepers: std.atomic.Value(u32) = .init(0),

    // Cache line 2: read-only job descriptor during worker execution
    job_fn: ?*const fn (ctx: *const anyopaque, start: usize, end: usize) void align(64) = null,
    job_ctx: *const anyopaque = undefined,
    job_total: usize = 0,
    job_grain: usize = 1,
    job_static: bool = false,

    // Cache line 3: contended dynamic chunk cursor
    cursor: std.atomic.Value(usize) align(64) = .init(0),

    // Cache line 4: completion counter & futex done flag
    workers_remaining: std.atomic.Value(u32) align(64) = .init(0),
    done_waiting: std.atomic.Value(u32) = .init(0),

    pub fn init(allocator: std.mem.Allocator, requested_threads: usize) !*ThreadPool {
        const resolved: usize = if (requested_threads == 0)
            @max(@as(usize, 1), @min(std.Thread.getCpuCount() catch 1, 32))
        else
            requested_threads;

        const pool = try allocator.create(ThreadPool);
        errdefer allocator.destroy(pool);

        const n_workers: usize = resolved - 1;
        const workers = try allocator.alloc(std.Thread, n_workers);
        errdefer allocator.free(workers);

        pool.* = .{
            .allocator = allocator,
            .io = std.Io.Threaded.global_single_threaded.io(),
            .num_threads = resolved,
            .workers = workers,
        };

        var spawned: usize = 0;
        errdefer {
            pool.signalStop();
            for (workers[0..spawned]) |thr| thr.join();
        }

        for (0..n_workers) |i| {
            workers[i] = try std.Thread.spawn(.{}, workerMain, .{ pool, i });
            spawned += 1;
        }

        return pool;
    }

    pub fn deinit(self: *ThreadPool) void {
        if (self.workers.len > 0) {
            self.signalStop();
            for (self.workers) |thr| thr.join();
        }
        self.allocator.free(self.workers);
        self.allocator.destroy(self);
    }

    fn wakeWorkers(self: *ThreadPool) void {
        if (comptime is_linux) {
            _ = self.wake_seq.fetchAdd(1, .seq_cst);
            if (self.sleepers.load(.seq_cst) > 0) {
                _ = std.os.linux.futex_3arg(&self.wake_seq.raw, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));
            }
        } else {
            if (self.sleepers.load(.seq_cst) > 0) {
                self.fallback.mutex.lockUncancelable(self.io);
                self.fallback.cv_work.broadcast(self.io);
                self.fallback.mutex.unlock(self.io);
            }
        }
    }

    fn waitForWork(self: *ThreadPool, seen_gen: u64) void {
        if (comptime is_linux) {
            const seq = self.wake_seq.load(.acquire);
            _ = self.sleepers.fetchAdd(1, .seq_cst);
            if (self.generation.load(.seq_cst) == seen_gen and self.stop.load(.acquire) == 0) {
                _ = std.os.linux.futex_4arg(&self.wake_seq.raw, .{ .cmd = .WAIT, .private = true }, seq, null);
            }
            _ = self.sleepers.fetchSub(1, .monotonic);
        } else {
            _ = self.sleepers.fetchAdd(1, .seq_cst);
            self.fallback.mutex.lockUncancelable(self.io);
            while (self.generation.load(.acquire) == seen_gen and self.stop.load(.acquire) == 0) {
                self.fallback.cv_work.waitUncancelable(self.io, &self.fallback.mutex);
            }
            self.fallback.mutex.unlock(self.io);
            _ = self.sleepers.fetchSub(1, .monotonic);
        }
    }

    fn notifyDone(self: *ThreadPool) void {
        if (comptime is_linux) {
            if (self.done_waiting.swap(0, .seq_cst) != 0) {
                _ = std.os.linux.futex_3arg(&self.done_waiting.raw, .{ .cmd = .WAKE, .private = true }, 1);
            }
        } else {
            self.fallback.mutex.lockUncancelable(self.io);
            self.fallback.cv_done.signal(self.io);
            self.fallback.mutex.unlock(self.io);
        }
    }

    fn waitForDone(self: *ThreadPool) void {
        const t0 = monotonicNs();
        var spins: u32 = 0;
        while (self.workers_remaining.load(.acquire) > 0) {
            std.atomic.spinLoopHint();
            spins +%= 1;
            if ((spins & 127) == 0 and (monotonicNs() - t0) >= SPIN_WAIT_NS) break;
        }
        if (self.workers_remaining.load(.acquire) == 0) return;

        if (comptime is_linux) {
            self.done_waiting.store(1, .seq_cst);
            while (self.workers_remaining.load(.seq_cst) > 0) {
                _ = std.os.linux.futex_4arg(&self.done_waiting.raw, .{ .cmd = .WAIT, .private = true }, 1, null);
            }
            self.done_waiting.store(0, .monotonic);
        } else {
            self.fallback.mutex.lockUncancelable(self.io);
            while (self.workers_remaining.load(.seq_cst) > 0) {
                self.fallback.cv_done.waitUncancelable(self.io, &self.fallback.mutex);
            }
            self.fallback.mutex.unlock(self.io);
        }
    }

    fn signalStop(self: *ThreadPool) void {
        self.stop.store(1, .release);
        _ = self.generation.fetchAdd(1, .release);
        if (comptime is_linux) {
            _ = self.wake_seq.fetchAdd(1, .seq_cst);
            _ = std.os.linux.futex_3arg(&self.wake_seq.raw, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));
        } else {
            self.fallback.mutex.lockUncancelable(self.io);
            self.fallback.cv_work.broadcast(self.io);
            self.fallback.mutex.unlock(self.io);
        }
    }

    fn executeJob(
        self: *ThreadPool,
        fn_ptr: *const fn (ctx: *const anyopaque, start: usize, end: usize) void,
        ctx_ptr: *const anyopaque,
        total: usize,
        grain: usize,
        is_static: bool,
        tid: usize,
    ) void {
        if (is_static) {
            const p = self.num_threads;
            const q = total / p;
            const r = total % p;
            const start = tid * q + @min(tid, r);
            const end = start + q + @intFromBool(tid < r);
            if (start < end) fn_ptr(ctx_ptr, start, end);
            return;
        }

        while (true) {
            const cur = self.cursor.fetchAdd(grain, .monotonic);
            if (cur >= total) break;
            const end = @min(cur +| grain, total);
            fn_ptr(ctx_ptr, cur, end);
        }
    }

    fn workerMain(self: *ThreadPool, tid: usize) void {
        var seen_gen: u64 = 0;
        while (true) {
            var cur_gen = self.generation.load(.acquire);
            if (cur_gen == seen_gen and self.stop.load(.acquire) == 0) {
                const t0 = monotonicNs();
                var spins: u32 = 0;
                while (true) {
                    std.atomic.spinLoopHint();
                    cur_gen = self.generation.load(.acquire);
                    if (cur_gen != seen_gen or self.stop.load(.acquire) != 0) break;
                    spins +%= 1;
                    if ((spins & 127) == 0 and (monotonicNs() - t0) >= SPIN_WAIT_NS) break;
                }
                if (cur_gen == seen_gen and self.stop.load(.acquire) == 0) {
                    self.waitForWork(seen_gen);
                    cur_gen = self.generation.load(.acquire);
                }
            }
            if (self.stop.load(.acquire) != 0) return;
            if (cur_gen == seen_gen) continue;

            seen_gen = cur_gen;
            const fn_ptr = self.job_fn.?;
            const ctx_ptr = self.job_ctx;
            const total = self.job_total;
            const grain = self.job_grain;
            const is_static = self.job_static;

            self.executeJob(fn_ptr, ctx_ptr, total, grain, is_static, tid);

            if (self.workers_remaining.fetchSub(1, .seq_cst) == 1) {
                self.notifyDone();
            }
        }
    }

    fn dispatch(
        self: *ThreadPool,
        total: usize,
        grain: usize,
        is_static: bool,
        ctx: anytype,
        comptime workFn: fn (@TypeOf(ctx), usize, usize) void,
    ) void {
        if (total == 0) return;
        const eff_grain = @max(grain, 1);
        const inline_thresh = if (is_static) 1 else eff_grain;
        if (self.num_threads == 1 or total <= inline_thresh) {
            workFn(ctx, 0, total);
            return;
        }

        const CtxType = @TypeOf(ctx);
        const ctx_copy: CtxType = ctx;
        const Adapter = struct {
            fn run(raw_ctx: *const anyopaque, start: usize, end: usize) void {
                const typed: *const CtxType = @ptrCast(@alignCast(raw_ctx));
                workFn(typed.*, start, end);
            }
        };

        self.submit_mutex.lockUncancelable(self.io);
        defer self.submit_mutex.unlock(self.io);

        self.job_fn = &Adapter.run;
        self.job_ctx = @ptrCast(&ctx_copy);
        self.job_total = total;
        self.job_grain = eff_grain;
        self.job_static = is_static;
        if (!is_static) {
            self.cursor.store(0, .release);
        }
        self.workers_remaining.store(@intCast(self.workers.len), .release);

        const next_gen = self.generation.load(.monotonic) +% 1;
        self.generation.store(next_gen, .seq_cst);
        self.wakeWorkers();

        self.executeJob(&Adapter.run, @ptrCast(&ctx_copy), total, eff_grain, is_static, self.workers.len);
        self.waitForDone();
        self.job_fn = null;
    }

    pub fn parallelFor(
        self: *ThreadPool,
        total: usize,
        grain: usize,
        ctx: anytype,
        comptime workFn: fn (@TypeOf(ctx), usize, usize) void,
    ) void {
        self.dispatch(total, grain, false, ctx, workFn);
    }

    /// Uniform-cost static partitioning with zero atomic cursor operations during the loop.
    pub fn parallelForStatic(
        self: *ThreadPool,
        total: usize,
        ctx: anytype,
        comptime workFn: fn (@TypeOf(ctx), usize, usize) void,
    ) void {
        self.dispatch(total, 1, true, ctx, workFn);
    }
};

test "ThreadPool inline (num_threads=1), auto (num_threads=0), dynamic and static dispatch" {
    const allocator = std.testing.allocator;

    const p1 = try ThreadPool.init(allocator, 1);
    defer p1.deinit();
    try std.testing.expectEqual(@as(usize, 1), p1.num_threads);
    try std.testing.expectEqual(@as(usize, 0), p1.workers.len);

    var arr1: [17]u32 = @splat(0);
    const Ctx = struct {
        buf: []u32,
        add: u32,
    };
    const work = struct {
        fn run(ctx: Ctx, start: usize, end: usize) void {
            for (start..end) |i| {
                ctx.buf[i] += ctx.add + @as(u32, @intCast(i));
            }
        }
    }.run;

    p1.parallelFor(arr1.len, 4, Ctx{ .buf = &arr1, .add = 10 }, work);
    for (arr1, 0..) |v, i| {
        try std.testing.expectEqual(@as(u32, 10 + @as(u32, @intCast(i))), v);
    }

    const p0 = try ThreadPool.init(allocator, 0);
    defer p0.deinit();
    try std.testing.expect(p0.num_threads >= 1 and p0.num_threads <= 32);

    const p4 = try ThreadPool.init(allocator, 4);
    defer p4.deinit();
    try std.testing.expectEqual(@as(usize, 4), p4.num_threads);

    var arr4: [1023]u32 = @splat(0);
    for (0..5) |_| {
        p4.parallelFor(arr4.len, 7, Ctx{ .buf = &arr4, .add = 1 }, work);
    }
    p4.parallelFor(0, 4, Ctx{ .buf = &arr4, .add = 999 }, work);
    for (arr4, 0..) |v, i| {
        try std.testing.expectEqual(@as(u32, 5 * (1 + @as(u32, @intCast(i)))), v);
    }

    // Verify parallelForStatic across exact, < num_threads, and 0 sizes.
    var arr_s: [259]u32 = @splat(0);
    p4.parallelForStatic(arr_s.len, Ctx{ .buf = &arr_s, .add = 3 }, work);
    for (arr_s, 0..) |v, i| {
        try std.testing.expectEqual(@as(u32, 3 + @as(u32, @intCast(i))), v);
    }
    var arr_small: [2]u32 = @splat(0);
    p4.parallelForStatic(arr_small.len, Ctx{ .buf = &arr_small, .add = 7 }, work);
    try std.testing.expectEqual(@as(u32, 7), arr_small[0]);
    try std.testing.expectEqual(@as(u32, 8), arr_small[1]);
    p4.parallelForStatic(0, Ctx{ .buf = &arr_small, .add = 100 }, work);
}
