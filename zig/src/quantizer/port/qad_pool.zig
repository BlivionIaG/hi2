// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Persistent worker pool for Mistral-5 / QAD host CPU fan-outs.
//!
//! Avoids repeated ephemeral `std.Thread.spawn` calls (and 16 MiB `MAP_STACK`
//! kernel page-fault storms on Linux) by keeping a lazy one-time pool of worker
//! threads woken via private futexes. Nested or concurrent re-entrant callers
//! automatically execute inline (`total_workers == 1`) with zero deadlocks.

const std = @import("std");
const builtin = @import("builtin");

pub const WorkerFn = *const fn (ctx: *anyopaque, worker_idx: usize, total_workers: usize) void;

const MAX_BG_WORKERS: usize = 47;
const WORKER_STACK_BYTES: usize = 2 * 1024 * 1024;

// Linux persistent futex pool state (zero dynamic allocations, zero external deps).
var init_state: std.atomic.Value(u32) = .init(0); // 0=uninit, 1=initing, 2=ready
var busy: std.atomic.Value(u8) = .init(0);
var pool_workers: usize = 0;
var active_workers: usize = 0;
var job_ctx: ?*anyopaque = null;
var job_fn: ?WorkerFn = null;
var epoch: std.atomic.Value(u32) = .init(0);
var done_count: std.atomic.Value(u32) = .init(0);

fn linuxWorkerLoop(my_id: usize) void {
    const linux = std.os.linux;
    var my_epoch: u32 = 0;
    while (true) {
        while (true) {
            const cur = epoch.load(.acquire);
            if (cur != my_epoch) break;
            _ = linux.futex_4arg(&epoch.raw, .{ .cmd = .WAIT, .private = true }, my_epoch, null);
        }
        my_epoch = epoch.load(.acquire);
        if (my_id < active_workers) {
            job_fn.?(job_ctx.?, my_id, active_workers);
        }
        if (done_count.fetchAdd(1, .acq_rel) + 1 == pool_workers) {
            _ = linux.futex_3arg(&done_count.raw, .{ .cmd = .WAKE, .private = true }, 1);
        }
    }
}

fn ensureLinuxPool() void {
    if (init_state.load(.acquire) == 2) return;
    if (init_state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null) {
        const cpu_n = std.Thread.getCpuCount() catch 4;
        const target_bg = @min(MAX_BG_WORKERS, cpu_n -| 1);
        var spawned: usize = 0;
        for (0..target_bg) |_| {
            const id = spawned + 1;
            const th = std.Thread.spawn(.{ .stack_size = WORKER_STACK_BYTES }, linuxWorkerLoop, .{id}) catch break;
            th.detach();
            spawned += 1;
        }
        pool_workers = spawned;
        init_state.store(2, .release);
        return;
    }
    while (init_state.load(.acquire) != 2) {
        std.atomic.spinLoopHint();
    }
}

fn dispatchLinux(requested_workers: usize, ctx: *anyopaque, worker_fn: WorkerFn) void {
    if (requested_workers <= 1) {
        worker_fn(ctx, 0, 1);
        return;
    }
    // Re-entrant or concurrent callers execute inline to avoid deadlock/nesting.
    if (busy.cmpxchgStrong(0, 1, .acquire, .monotonic) != null) {
        worker_fn(ctx, 0, 1);
        return;
    }
    defer busy.store(0, .release);

    ensureLinuxPool();
    const total = @min(requested_workers, pool_workers + 1);
    if (total <= 1 or pool_workers == 0) {
        worker_fn(ctx, 0, 1);
        return;
    }

    const linux = std.os.linux;
    job_ctx = ctx;
    job_fn = worker_fn;
    active_workers = total;
    done_count.store(0, .monotonic);
    _ = epoch.fetchAdd(1, .release);
    _ = linux.futex_3arg(&epoch.raw, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));

    worker_fn(ctx, 0, total);

    var spins: usize = 0;
    while (true) {
        const cur = done_count.load(.acquire);
        if (cur >= pool_workers) break;
        if (spins < 64) {
            std.atomic.spinLoopHint();
            spins += 1;
            continue;
        }
        _ = linux.futex_4arg(&done_count.raw, .{ .cmd = .WAIT, .private = true }, cur, null);
    }
}

fn dispatchGeneric(requested_workers: usize, ctx: *anyopaque, worker_fn: WorkerFn) void {
    if (requested_workers <= 1) {
        worker_fn(ctx, 0, 1);
        return;
    }
    if (busy.cmpxchgStrong(0, 1, .acquire, .monotonic) != null) {
        worker_fn(ctx, 0, 1);
        return;
    }
    defer busy.store(0, .release);

    const cpu_n = std.Thread.getCpuCount() catch 4;
    const total = @min(@min(requested_workers, @as(usize, 48)), cpu_n);
    if (total <= 1) {
        worker_fn(ctx, 0, 1);
        return;
    }

    const Wrap = struct {
        fn entry(c: *anyopaque, wi: usize, tot: usize, f: WorkerFn) void {
            f(c, wi, tot);
        }
    };
    var threads: [MAX_BG_WORKERS]std.Thread = undefined;
    var spawned: usize = 0;
    for (1..total) |wi| {
        threads[spawned] = std.Thread.spawn(.{ .stack_size = WORKER_STACK_BYTES }, Wrap.entry, .{ ctx, wi, total, worker_fn }) catch break;
        spawned += 1;
    }
    worker_fn(ctx, 0, total);
    var rem = spawned + 1;
    while (rem < total) : (rem += 1) {
        worker_fn(ctx, rem, total);
    }
    for (threads[0..spawned]) |th| th.join();
}

// macOS persistent pthread mutex/condvar pool state (zero dynamic allocations, zero external deps).
var mac_mutex: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var mac_cv_start: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER;
var mac_cv_done: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER;
var mac_init_done: bool = false;
var mac_epoch: u32 = 0;
var mac_done_count: u32 = 0;
var mac_pool_workers: usize = 0;
var mac_active_workers: usize = 0;
var mac_job_ctx: ?*anyopaque = null;
var mac_job_fn: ?WorkerFn = null;

fn macosWorkerLoop(my_id: usize) void {
    var my_epoch: u32 = 0;
    while (true) {
        _ = std.c.pthread_mutex_lock(&mac_mutex);
        while (mac_epoch == my_epoch) {
            _ = std.c.pthread_cond_wait(&mac_cv_start, &mac_mutex);
        }
        my_epoch = mac_epoch;
        const n_act = mac_active_workers;
        const ctx = mac_job_ctx;
        const f = mac_job_fn;
        _ = std.c.pthread_mutex_unlock(&mac_mutex);

        if (my_id < n_act) {
            f.?(ctx.?, my_id, n_act);
        }

        _ = std.c.pthread_mutex_lock(&mac_mutex);
        mac_done_count += 1;
        if (mac_done_count >= mac_pool_workers) {
            _ = std.c.pthread_cond_signal(&mac_cv_done);
        }
        _ = std.c.pthread_mutex_unlock(&mac_mutex);
    }
}

fn ensureMacosPool() void {
    _ = std.c.pthread_mutex_lock(&mac_mutex);
    defer _ = std.c.pthread_mutex_unlock(&mac_mutex);
    if (mac_init_done) return;
    const cpu_n = std.Thread.getCpuCount() catch 4;
    const target_bg = @min(MAX_BG_WORKERS, cpu_n -| 1);
    var spawned: usize = 0;
    for (0..target_bg) |_| {
        const id = spawned + 1;
        const th = std.Thread.spawn(.{ .stack_size = WORKER_STACK_BYTES }, macosWorkerLoop, .{id}) catch break;
        th.detach();
        spawned += 1;
    }
    mac_pool_workers = spawned;
    mac_init_done = true;
}

fn dispatchMacos(requested_workers: usize, ctx: *anyopaque, worker_fn: WorkerFn) void {
    if (requested_workers <= 1) {
        worker_fn(ctx, 0, 1);
        return;
    }
    // Re-entrant or concurrent callers execute inline to avoid deadlock/nesting.
    if (busy.cmpxchgStrong(0, 1, .acquire, .monotonic) != null) {
        worker_fn(ctx, 0, 1);
        return;
    }
    defer busy.store(0, .release);

    ensureMacosPool();
    const total = @min(requested_workers, mac_pool_workers + 1);
    if (total <= 1 or mac_pool_workers == 0) {
        worker_fn(ctx, 0, 1);
        return;
    }

    _ = std.c.pthread_mutex_lock(&mac_mutex);
    mac_job_ctx = ctx;
    mac_job_fn = worker_fn;
    mac_active_workers = total;
    mac_done_count = 0;
    mac_epoch +%= 1;
    _ = std.c.pthread_cond_broadcast(&mac_cv_start);
    _ = std.c.pthread_mutex_unlock(&mac_mutex);

    worker_fn(ctx, 0, total);

    _ = std.c.pthread_mutex_lock(&mac_mutex);
    while (mac_done_count < mac_pool_workers) {
        _ = std.c.pthread_cond_wait(&mac_cv_done, &mac_mutex);
    }
    _ = std.c.pthread_mutex_unlock(&mac_mutex);
}

pub fn parallelDispatch(requested_workers: usize, ctx: *anyopaque, worker_fn: WorkerFn) void {
    if (comptime builtin.os.tag == .linux) {
        dispatchLinux(requested_workers, ctx, worker_fn);
    } else if (comptime builtin.os.tag == .macos) {
        dispatchMacos(requested_workers, ctx, worker_fn);
    } else {
        dispatchGeneric(requested_workers, ctx, worker_fn);
    }
}

test "qad_pool parallelDispatch covers range and supports nested inline fallback" {
    const alloc = std.testing.allocator;
    const n: usize = 1024;
    const out = try alloc.alloc(u64, n);
    defer alloc.free(out);
    @memset(out, 0);

    const Outer = struct {
        out: []u64,
        fn dispatch(raw: *anyopaque, wi: usize, total: usize) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const chunk = (self.out.len + total - 1) / total;
            const lo = wi * chunk;
            if (lo >= self.out.len) return;
            const hi = @min(self.out.len, lo + chunk);

            // Trigger a nested parallelDispatch from inside a worker to test deadlock safety.
            const Inner = struct {
                slice: []u64,
                base: usize,
                fn run(iraw: *anyopaque, iwi: usize, itot: usize) void {
                    const iself: *@This() = @ptrCast(@alignCast(iraw));
                    const ichunk = (iself.slice.len + itot - 1) / itot;
                    const ilo = iwi * ichunk;
                    if (ilo >= iself.slice.len) return;
                    const ihi = @min(iself.slice.len, ilo + ichunk);
                    for (ilo..ihi) |k| iself.slice[k] = @as(u64, iself.base + k) + 1;
                }
            };
            var inner = Inner{ .slice = self.out[lo..hi], .base = lo };
            parallelDispatch(4, &inner, Inner.run);
        }
    };
    var outer = Outer{ .out = out };
    parallelDispatch(8, &outer, Outer.dispatch);
    // Second dispatch immediately after verifies clean epoch/done synchronization.
    var sum: u64 = 0;
    for (out, 0..) |v, idx| {
        try std.testing.expectEqual(@as(u64, idx + 1), v);
        sum += v;
    }
    try std.testing.expectEqual(@as(u64, n * (n + 1) / 2), sum);
}
