//! Shared double-buffered VCN hardware JPEG decode slot + KFD PRIME DMA-BUF import pool.
//! Used by Inkling2, LFM3-Omni, and Qwen4 vision pipelines.
const std = @import("std");
const hal = @import("../hal/hal.zig");
const vcn = @import("../hal/vcn.zig");

pub const Nv12Frame = struct {
    y_va: u64,
    uv_va: u64,
    y_pitch: u32,
    uv_pitch: u32,
    width: u32,
    height: u32,
    is_gray: bool,
};

pub const VcnJob = struct {
    slot: usize,
    view: vcn.DecodedFrameView,
};

pub const VcnVisionPool = struct {
    pub const NUM_SLOTS: usize = 2;

    device: hal.DeviceHAL,
    dev_idx: u32,
    vcn_slots: [NUM_SLOTS]vcn.VcnSlot = .{ .{}, .{} },
    kfd_bufs: [NUM_SLOTS]?hal.GpuBuf = .{ null, null },
    kfd_gens: [NUM_SLOTS]u64 = .{ 0, 0 },
    q1_sigs: [NUM_SLOTS]hal.Signal,
    q1_pending: [NUM_SLOTS]bool = .{ false, false },
    rgb_stage: ?hal.GpuBuf = null,
    rgb_sig: hal.Signal,
    rgb_pending: bool = false,

    pub fn init(device: hal.DeviceHAL, dev_idx: u32) !VcnVisionPool {
        const sig0 = try device.allocSignal(dev_idx);
        errdefer device.freeSignal(dev_idx, sig0);
        const sig1 = try device.allocSignal(dev_idx);
        errdefer device.freeSignal(dev_idx, sig1);
        const rsig = try device.allocSignal(dev_idx);
        return .{
            .device = device,
            .dev_idx = dev_idx,
            .q1_sigs = .{ sig0, sig1 },
            .rgb_sig = rsig,
        };
    }

    pub fn waitSlotGpu(self: *VcnVisionPool, q: hal.QueueHandle, s: usize) !void {
        if (self.q1_pending[s]) {
            try self.device.waitSignal(q, &self.q1_sigs[s], 5_000_000_000);
            self.q1_pending[s] = false;
        }
    }

    pub fn waitPending(self: *VcnVisionPool, q1: hal.QueueHandle) !void {
        for (0..NUM_SLOTS) |s| try self.waitSlotGpu(q1, s);
        if (self.rgb_pending) {
            try self.device.waitSignal(q1, &self.rgb_sig, 5_000_000_000);
            self.rgb_pending = false;
        }
    }

    pub fn deinit(self: *VcnVisionPool, vctx: ?*vcn.VcnContext, q1: ?hal.QueueHandle) void {
        if (q1) |queue| {
            self.waitPending(queue) catch {};
        }
        for (0..NUM_SLOTS) |s| {
            if (self.kfd_bufs[s]) |buf| {
                self.device.freeMem(buf);
                self.kfd_bufs[s] = null;
            }
            if (vctx) |vc| {
                vc.deinitSlot(&self.vcn_slots[s]);
            }
            self.device.freeSignal(self.dev_idx, self.q1_sigs[s]);
        }
        if (self.rgb_stage) |st| {
            self.device.freeMem(st);
            self.rgb_stage = null;
        }
        self.device.freeSignal(self.dev_idx, self.rgb_sig);
    }

    pub fn ensureKfdImport(self: *VcnVisionPool, s: usize, view: vcn.DecodedFrameView) !hal.GpuBuf {
        if (self.kfd_bufs[s]) |buf| {
            if (self.kfd_gens[s] == view.dst_generation) return buf;
            self.device.freeMem(buf);
            self.kfd_bufs[s] = null;
        }
        const imported = try self.device.importDmabuf(self.dev_idx, view.dmabuf_fd, view.bo_size);
        self.kfd_bufs[s] = imported;
        self.kfd_gens[s] = view.dst_generation;
        return imported;
    }

    pub fn ensureRgbStage(self: *VcnVisionPool, need: usize) !hal.GpuBuf {
        if (self.rgb_stage) |st| {
            if (st.size >= need) return st;
            self.device.freeMem(st);
            self.rgb_stage = null;
        }
        const alloc_sz = @max(need, 4 * 1024 * 1024);
        const st = try self.device.allocMem(self.dev_idx, alloc_sz, .host_pinned);
        self.rgb_stage = st;
        return st;
    }

    pub fn submitJpeg(
        self: *VcnVisionPool,
        vctx_opt: ?*vcn.VcnContext,
        q: hal.QueueHandle,
        slot_idx: usize,
        jpeg_bytes: []const u8,
    ) !VcnJob {
        const vc = vctx_opt orelse return error.UnsupportedImageFormat;
        try self.waitSlotGpu(q, slot_idx);
        const view = try vc.submitJpegToSlot(&self.vcn_slots[slot_idx], jpeg_bytes);
        return .{ .slot = slot_idx, .view = view };
    }

    pub fn finishJpeg(
        self: *VcnVisionPool,
        vctx_opt: ?*vcn.VcnContext,
        job: VcnJob,
    ) !Nv12Frame {
        const vc = vctx_opt orelse return error.UnsupportedImageFormat;
        try vc.waitSlot(&self.vcn_slots[job.slot]);
        const buf = try self.ensureKfdImport(job.slot, job.view);
        return .{
            .y_va = buf.va,
            .uv_va = buf.va + job.view.uv_offset,
            .y_pitch = job.view.y_pitch,
            .uv_pitch = job.view.uv_pitch,
            .width = job.view.width,
            .height = job.view.height,
            .is_gray = job.view.is_gray,
        };
    }

    pub fn markSlotGpuBusy(self: *VcnVisionPool, q: hal.QueueHandle, slot_idx: usize) !void {
        try self.device.submitBarrier(q, &.{}, &self.q1_sigs[slot_idx]);
        self.q1_pending[slot_idx] = true;
    }
};
