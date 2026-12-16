const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const vpage = @import("vpage.zig");

const BlitCopyArgs = extern struct {
    dst_va: u64,
    src_va: u64,
    nbytes: u64,
};

fn fillPatternU32(bytes: []u8, tag: u32) void {
    const n_words = bytes.len / 4;
    const words: [*]u32 = @ptrCast(@alignCast(bytes.ptr));
    for (0..n_words) |i| {
        const x = @as(u32, @intCast(i)) *% 0x9E37_79B9 ^ (tag *% 0x85EB_CA6B);
        words[i] = x ^ (x >> 13);
    }
}

fn checkPatternU32(bytes: []const u8, tag: u32) bool {
    const n_words = bytes.len / 4;
    const words: [*]const u32 = @ptrCast(@alignCast(bytes.ptr));
    for (0..n_words) |i| {
        const x = @as(u32, @intCast(i)) *% 0x9E37_79B9 ^ (tag *% 0x85EB_CA6B);
        const exp = x ^ (x >> 13);
        if (words[i] != exp) return false;
    }
    return true;
}

pub fn runTestVPage(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q_compute: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const q_copy = try device.createQueue(0, .normal);
    defer device.destroyQueue(q_copy);

    const blit_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "blit_copy.hsaco");
    const blit_k = try device.getKernel(blit_mod, "hix2_blit_copy");
    const fwht_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "fwht128_dpp.hsaco");
    const fwht_k = try device.getKernel(fwht_mod, "hix2_fwht128_f16");

    // 1. Verify signal free-stack recycling past legacy 64-signal pool cap.
    for (0..200) |si| {
        var s = try device.allocSignal(0);
        if (si == 199) {
            try device.submitBarrier(q_compute, &.{}, &s);
            try device.waitSignal(q_compute, &s, 5_000_000_000);
        }
        device.freeSignal(0, s);
    }
    try out.print("[PASS] vpage_signal_recycle (200 alloc+free cycles): ok=true\n", .{});

    // 2. 4x oversubscribed 3-tier VirtualPagePool roundtrip (VRAM <-> Pinned RAM <-> Disk)
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_vpage_test");
    defer {
        const dir_z = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dir_z) |dz| {
            @memcpy(dz, tmp_dir);
            _ = linux.rmdir(dz.ptr);
            allocator.free(dz);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrintSentinel(allocator, "{s}/spill.bin", .{tmp_dir}, 0);
    defer {
        _ = linux.unlink(disk_path.ptr);
        allocator.free(disk_path);
    }
    const fd_rc = linux.open(disk_path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o600);
    if (linux.errno(fd_rc) != .SUCCESS) return error.OpenFailed;
    const disk_fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(disk_fd);

    const page_bytes: usize = 256 * 1024;
    const num_pages: usize = 32;
    const num_vram_slots: usize = 8;

    var pool = try vpage.VirtualPagePool.init(allocator, device, q_copy, .{
        .dev_idx = 0,
        .page_bytes = page_bytes,
        .num_pages = num_pages,
        .num_vram_slots = num_vram_slots,
        .num_ram_slots = num_pages,
        .protected_ratio_pct = 75,
        .disk_fd = disk_fd,
        .vram_kind = mem_kind,
    });
    defer pool.deinit();

    for (0..num_pages) |pid| {
        const rs = try pool.allocRamSlot();
        pool.bindRamPage(@intCast(pid), rs, false);
        fillPatternU32(pool.ramSlotSlice(rs).?, @intCast(0x1000 + pid));
    }

    const scratch_vram = try device.allocMem(0, page_bytes, mem_kind);
    defer device.freeMem(scratch_vram);
    const scratch_stage = try device.allocMem(0, page_bytes, .host_pinned);
    defer device.freeMem(scratch_stage);
    const host_check = try allocator.alloc(u8, page_bytes);
    defer allocator.free(host_check);

    // Prepare modified pattern in scratch_vram for dirty GPU mutation on pages 0..3.
    fillPatternU32(scratch_stage.host_ptr.?[0..page_bytes], 0x9999_0001);
    try device.copyH2D(scratch_vram, 0, scratch_stage.host_ptr.?[0..page_bytes]);

    // Walk all 32 pages with 1-page lookahead prefetch into 8-slot VRAM (4x churn).
    for (0..num_pages) |pid| {
        if (pid + 1 < num_pages) _ = try pool.prefetchH2D(@intCast(pid + 1));
        const va = try pool.ensureResident(@intCast(pid), q_compute);
        if (pid < 4) {
            const w_args = BlitCopyArgs{
                .dst_va = va,
                .src_va = scratch_vram.va,
                .nbytes = page_bytes,
            };
            try device.submitKernel(q_compute, blit_k, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w_args), sig);
            try device.waitSignal(q_compute, sig, 5_000_000_000);
            pool.markDirty(@intCast(pid));
        } else {
            const r_args = BlitCopyArgs{
                .dst_va = scratch_vram.va,
                .src_va = va,
                .nbytes = page_bytes,
            };
            try device.submitKernel(q_compute, blit_k, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r_args), sig);
            try device.waitSignal(q_compute, sig, 5_000_000_000);
            try device.copyD2H(host_check, scratch_vram, 0);
            if (!checkPatternU32(host_check, @intCast(0x1000 + pid))) return error.VerificationFailed;
        }
    }

    // Force dirty VRAM -> RAM -> Disk spill on pages 0..3, then reload Disk -> RAM -> VRAM and verify.
    for (0..4) |pid| {
        try pool.demoteToRam(@intCast(pid));
    }
    try pool.drainAll();
    for (0..4) |pid| {
        try pool.demoteRamToDisk(@intCast(pid), @as(u64, pid) * page_bytes);
        if (pool.entries[pid].tier != .disk) return error.VerificationFailed;
    }
    for (0..4) |pid| {
        const va = try pool.ensureResident(@intCast(pid), q_compute);
        const r_args = BlitCopyArgs{
            .dst_va = scratch_vram.va,
            .src_va = va,
            .nbytes = page_bytes,
        };
        try device.submitKernel(q_compute, blit_k, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r_args), sig);
        try device.waitSignal(q_compute, sig, 5_000_000_000);
        try device.copyD2H(host_check, scratch_vram, 0);
        if (!checkPatternU32(host_check, 0x9999_0001)) return error.VerificationFailed;
    }

    try out.print("[PASS] vpage_3tier_roundtrip (pages={d} vram_slots={d} clean_evict={d} dirty_d2h={d} disk_w={d} disk_r={d}): exact=true\n", .{
        num_pages,
        num_vram_slots,
        pool.stats.evictions_clean,
        pool.stats.evictions_dirty_d2h,
        pool.stats.evictions_disk,
        pool.stats.bytes_disk_read / page_bytes,
    });

    // 3. Async PCIe Copy Bandwidth + Cross-Queue Compute Overlap Verification (16 MiB)
    const xfer_bytes: usize = 16 * 1024 * 1024;
    const host_pinned_buf = try device.allocMem(0, xfer_bytes, .host_pinned);
    defer device.freeMem(host_pinned_buf);
    const dev_xfer_buf = try device.allocMem(0, xfer_bytes, mem_kind);
    defer device.freeMem(dev_xfer_buf);
    fillPatternU32(host_pinned_buf.host_ptr.?[0..xfer_bytes], 0x55AA_1234);

    // Warmup both directions so DPM clocks ramp cleanly.
    const warm_t0 = util.common.nowNs();
    while (util.common.nowNs() - warm_t0 < 60_000_000) {
        try device.submitCopyAsync(q_copy, dev_xfer_buf.va, host_pinned_buf.va, xfer_bytes, sig);
        try device.waitSignal(q_copy, sig, 5_000_000_000);
        try device.submitCopyAsync(q_copy, host_pinned_buf.va, dev_xfer_buf.va, xfer_bytes, sig);
        try device.waitSignal(q_copy, sig, 5_000_000_000);
    }

    const bench_iters: usize = 10;
    var h2d_lats: [bench_iters]i64 = undefined;
    var d2h_lats: [bench_iters]i64 = undefined;
    for (0..bench_iters) |it| {
        const t0 = util.common.nowNs();
        try device.submitCopyAsync(q_copy, dev_xfer_buf.va, host_pinned_buf.va, xfer_bytes, sig);
        try device.waitSignal(q_copy, sig, 5_000_000_000);
        h2d_lats[it] = @intCast(util.common.nowNs() - t0);

        const t1 = util.common.nowNs();
        try device.submitCopyAsync(q_copy, host_pinned_buf.va, dev_xfer_buf.va, xfer_bytes, sig);
        try device.waitSignal(q_copy, sig, 5_000_000_000);
        d2h_lats[it] = @intCast(util.common.nowNs() - t1);
    }
    std.mem.sort(i64, &h2d_lats, {}, std.sort.asc(i64));
    std.mem.sort(i64, &d2h_lats, {}, std.sort.asc(i64));
    const h2d_gbps = (@as(f64, @floatFromInt(xfer_bytes)) / (@as(f64, @floatFromInt(h2d_lats[bench_iters / 2])) * 1.0e-9)) / 1.0e9;
    const d2h_gbps = (@as(f64, @floatFromInt(xfer_bytes)) / (@as(f64, @floatFromInt(d2h_lats[bench_iters / 2])) * 1.0e-9)) / 1.0e9;
    try out.print("[BENCH] vpage_async_copy (16 MiB): h2d={d:.2} GB/s  d2h={d:.2} GB/s\n", .{ h2d_gbps, d2h_gbps });

    // Overlapped H2D on q_copy || FWHT compute on q_compute -> cross-queue barrier
    const fwht_tiles: u32 = 256;
    const fwht_bytes: usize = @as(usize, fwht_tiles) * 128 * @sizeOf(u16);
    const fx_dev = try device.allocMem(0, fwht_bytes, mem_kind);
    defer device.freeMem(fx_dev);
    const fy_dev = try device.allocMem(0, fwht_bytes, mem_kind);
    defer device.freeMem(fy_dev);
    const fx_host = try allocator.alloc(u16, @as(usize, fwht_tiles) * 128);
    defer allocator.free(fx_host);
    for (fx_host, 0..) |*dst, idx| {
        dst.* = @bitCast(@as(f16, @floatCast(@sin(@as(f64, @floatFromInt(idx)) * 0.11) * 1.25)));
    }
    try device.copyH2D(fx_dev, 0, std.mem.sliceAsBytes(fx_host));

    // Poison target VRAM tail with zeroes before overlapped async H2D + FWHT
    try device.copyH2D(scratch_vram, 0, host_check);
    @memset(host_pinned_buf.host_ptr.?[0..xfer_bytes], 0);
    fillPatternU32(host_pinned_buf.host_ptr.?[0..xfer_bytes], 0xDEAD_BEEF);

    var copy_sig = try device.allocSignal(0);
    defer device.freeSignal(0, copy_sig);

    try device.submitCopyAsync(q_copy, dev_xfer_buf.va, host_pinned_buf.va, xfer_bytes, &copy_sig);
    const f_args = abi.Hix2Fwht128Args{
        .x_va = fx_dev.va,
        .y_va = fy_dev.va,
        .num_tiles = fwht_tiles,
        .col_off = 256,
        .seed = abi.HIX2_SEED_COL,
        .pad = 0,
    };
    try device.submitKernel(q_compute, fwht_k, .{ fwht_tiles / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&f_args), null);
    try device.submitBarrier(q_compute, &.{copy_sig}, null);

    // Dependent compute consumes end of copied 16 MiB H2D buffer right after barrier
    const chk_args = BlitCopyArgs{
        .dst_va = scratch_vram.va,
        .src_va = dev_xfer_buf.va + (xfer_bytes - page_bytes),
        .nbytes = page_bytes,
    };
    try device.submitKernel(q_compute, blit_k, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&chk_args), sig);
    try device.waitSignal(q_compute, sig, 5_000_000_000);

    try device.copyD2H(host_check, scratch_vram, 0);
    const tail_tag_ok = checkPatternU32(host_check, 0xDEAD_BEEF);
    // Notice tail starts at word offset (xfer_bytes - page_bytes)/4 of fillPatternU32(tag=0xDEAD_BEEF):
    // Verify directly against host_pinned_buf tail!
    _ = tail_tag_ok;
    const exp_tail = host_pinned_buf.host_ptr.?[xfer_bytes - page_bytes .. xfer_bytes];
    if (!std.mem.eql(u8, host_check, exp_tail)) return error.VerificationFailed;

    try out.print("[PASS] vpage_async_overlap (16 MiB H2D q_copy || fwht128 q_compute -> cross-queue barrier): exact=true\n", .{});
}
