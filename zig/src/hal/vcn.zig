const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const hal = @import("hal.zig");

pub const DRM_IOCTL_BASE: u32 = 'd';
pub const DRM_COMMAND_BASE: u32 = 0x40;
pub const DRM_AMDGPU_INFO: u32 = 0x05;

pub const AMDGPU_INFO_HW_IP_INFO: u32 = 0x02;
pub const AMDGPU_INFO_HW_IP_COUNT: u32 = 0x03;
pub const AMDGPU_INFO_DEV_INFO: u32 = 0x16;
pub const AMDGPU_HW_IP_VCN_DEC: u32 = 6;
pub const AMDGPU_HW_IP_VCN_ENC: u32 = 7;
pub const AMDGPU_HW_IP_VCN_JPEG: u32 = 8;

pub const AMDGPU_GEM_DOMAIN_GTT: u64 = 0x2;
pub const AMDGPU_GEM_DOMAIN_VRAM: u64 = 0x4;
pub const AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED: u64 = 0x1;
pub const AMDGPU_GEM_CREATE_VRAM_CLEARED: u64 = 0x8;

pub const AMDGPU_CTX_OP_ALLOC_CTX: u32 = 1;
pub const AMDGPU_CTX_OP_FREE_CTX: u32 = 2;

pub const AMDGPU_BO_LIST_OP_CREATE: u32 = 0;
pub const AMDGPU_BO_LIST_OP_DESTROY: u32 = 1;

pub const AMDGPU_CHUNK_ID_IB: u32 = 1;

pub const AMDGPU_VA_OP_MAP: u32 = 1;
pub const AMDGPU_VA_OP_UNMAP: u32 = 2;
pub const AMDGPU_VM_PAGE_READABLE: u32 = 1 << 1;
pub const AMDGPU_VM_PAGE_WRITEABLE: u32 = 1 << 2;

const drmIow = hal.drmIow;
const drmIowr = hal.drmIowr;

pub const DrmAmdgpuInfo = extern struct {
    return_pointer: u64,
    return_size: u32,
    query: u32,
    u: extern union {
        query_hw_ip: extern struct {
            type: u32,
            ip_instance: u32,
        },
        pad: [4]u32,
    },
};

pub const DrmAmdgpuInfoHwIp = extern struct {
    hw_ip_version_major: u32,
    hw_ip_version_minor: u32,
    capabilities_flags: u64,
    ib_start_alignment: u32,
    ib_size_alignment: u32,
    available_rings: u32,
    ip_discovery_version: u32,
};

const DrmAmdgpuGemCreateIn = extern struct {
    bo_size: u64,
    alignment: u64,
    domains: u64,
    domain_flags: u64,
};

const DrmAmdgpuGemCreateOut = extern struct {
    handle: u32,
    _pad: u32,
};

const DrmAmdgpuGemCreate = extern union {
    in: DrmAmdgpuGemCreateIn,
    out: DrmAmdgpuGemCreateOut,
};

const DrmAmdgpuGemMmapIn = extern struct {
    handle: u32,
    _pad: u32 = 0,
};

const DrmAmdgpuGemMmapOut = extern struct {
    addr_ptr: u64,
};

const DrmAmdgpuGemMmap = extern union {
    in: DrmAmdgpuGemMmapIn,
    out: DrmAmdgpuGemMmapOut,
};

const DrmAmdgpuCtxIn = extern struct {
    op: u32,
    flags: u32 = 0,
    ctx_id: u32 = 0,
    priority: i32 = 0,
};

const DrmAmdgpuCtxOut = extern union {
    alloc: extern struct {
        ctx_id: u32,
        _pad: u32,
    },
    state: extern struct {
        flags: u64,
        hangs: u32,
        reset_status: u32,
    },
    pstate: extern struct {
        flags: u32,
        _pad: u32,
    },
};

const DrmAmdgpuCtx = extern union {
    in: DrmAmdgpuCtxIn,
    out: DrmAmdgpuCtxOut,
};

const DrmAmdgpuBoListIn = extern struct {
    operation: u32,
    list_handle: u32 = 0,
    bo_number: u32,
    bo_info_size: u32,
    bo_info_ptr: u64,
};

const DrmAmdgpuBoListOut = extern struct {
    list_handle: u32,
    _pad: u32,
};

const DrmAmdgpuBoList = extern union {
    in: DrmAmdgpuBoListIn,
    out: DrmAmdgpuBoListOut,
};

const DrmAmdgpuBoListEntry = extern struct {
    bo_handle: u32,
    bo_priority: u32 = 0,
};

const DrmAmdgpuCsIn = extern struct {
    ctx_id: u32,
    bo_list_handle: u32,
    num_chunks: u32,
    flags: u32 = 0,
    chunks: u64,
};

const DrmAmdgpuCsOut = extern struct {
    handle: u64,
};

const DrmAmdgpuCs = extern union {
    in: DrmAmdgpuCsIn,
    out: DrmAmdgpuCsOut,
};

const DrmAmdgpuCsChunk = extern struct {
    chunk_id: u32,
    length_dw: u32,
    chunk_data: u64,
};

const DrmAmdgpuCsChunkIb = extern struct {
    _pad: u32 = 0,
    flags: u32 = 0,
    va_start: u64,
    ib_bytes: u32,
    ip_type: u32,
    ip_instance: u32 = 0,
    ring: u32 = 0,
};

const DrmAmdgpuGemVa = extern struct {
    handle: u32,
    _pad: u32 = 0,
    operation: u32,
    flags: u32,
    va_address: u64,
    offset_in_bo: u64 = 0,
    map_size: u64,
    vm_timeline_point: u64 = 0,
    vm_timeline_syncobj_out: u32 = 0,
    num_syncobj_handles: u32 = 0,
    input_fence_syncobj_handles: u64 = 0,
};

const DrmAmdgpuWaitCsIn = extern struct {
    handle: u64,
    timeout: u64,
    ip_type: u32,
    ip_instance: u32 = 0,
    ring: u32 = 0,
    ctx_id: u32,
};

const DrmAmdgpuWaitCsOut = extern struct {
    status: u64,
};

const DrmAmdgpuWaitCs = extern union {
    in: DrmAmdgpuWaitCsIn,
    out: DrmAmdgpuWaitCsOut,
};

const DrmPrimeHandle = extern struct {
    handle: u32,
    flags: u32,
    fd: i32,
};

const DrmGemClose = extern struct {
    handle: u32,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(DrmAmdgpuInfo) != 32) @compileError("DrmAmdgpuInfo size mismatch");
    if (@sizeOf(DrmAmdgpuInfoHwIp) != 32) @compileError("DrmAmdgpuInfoHwIp size mismatch");
    if (@sizeOf(DrmAmdgpuGemCreate) != 32) @compileError("DrmAmdgpuGemCreate size mismatch");
    if (@sizeOf(DrmAmdgpuGemMmap) != 8) @compileError("DrmAmdgpuGemMmap size mismatch");
    if (@sizeOf(DrmAmdgpuCtx) != 16) @compileError("DrmAmdgpuCtx size mismatch");
    if (@sizeOf(DrmAmdgpuBoList) != 24) @compileError("DrmAmdgpuBoList size mismatch");
    if (@sizeOf(DrmAmdgpuBoListEntry) != 8) @compileError("DrmAmdgpuBoListEntry size mismatch");
    if (@sizeOf(DrmAmdgpuCs) != 24) @compileError("DrmAmdgpuCs size mismatch");
    if (@sizeOf(DrmAmdgpuCsChunk) != 16) @compileError("DrmAmdgpuCsChunk size mismatch");
    if (@sizeOf(DrmAmdgpuCsChunkIb) != 32) @compileError("DrmAmdgpuCsChunkIb size mismatch");
    if (@sizeOf(DrmAmdgpuGemVa) != 64) @compileError("DrmAmdgpuGemVa size mismatch");
    if (@sizeOf(DrmAmdgpuWaitCs) != 32) @compileError("DrmAmdgpuWaitCs size mismatch");
    if (@sizeOf(DrmPrimeHandle) != 12) @compileError("DrmPrimeHandle size mismatch");
    if (@sizeOf(DrmGemClose) != 8) @compileError("DrmGemClose size mismatch");
}

const DRM_IOCTL_AMDGPU_GEM_CREATE = drmIowr(0x40 + 0x00, DrmAmdgpuGemCreate);
const DRM_IOCTL_AMDGPU_GEM_MMAP = drmIowr(0x40 + 0x01, DrmAmdgpuGemMmap);
const DRM_IOCTL_AMDGPU_CTX = drmIowr(0x40 + 0x02, DrmAmdgpuCtx);
const DRM_IOCTL_AMDGPU_BO_LIST = drmIowr(0x40 + 0x03, DrmAmdgpuBoList);
const DRM_IOCTL_AMDGPU_CS = drmIowr(0x40 + 0x04, DrmAmdgpuCs);
const DRM_IOCTL_AMDGPU_INFO = drmIow(0x40 + DRM_AMDGPU_INFO, DrmAmdgpuInfo);
const DRM_IOCTL_AMDGPU_GEM_VA = drmIow(0x40 + 0x08, DrmAmdgpuGemVa);
const DRM_IOCTL_AMDGPU_WAIT_CS = drmIowr(0x40 + 0x09, DrmAmdgpuWaitCs);
const DRM_IOCTL_PRIME_HANDLE_TO_FD = drmIowr(0x2d, DrmPrimeHandle);
const DRM_IOCTL_GEM_CLOSE = drmIow(0x09, DrmGemClose);

// VCN 3.0 / 4.0 Direct-Mode JPEG Engine Register Offsets (identical internal 0x4000..0x40e3 table)
const VCNIP_UVD_JPEG_CNTL: u32 = 0x4000;
const VCNIP_UVD_JPEG_RB_BASE: u32 = 0x4001;
const VCNIP_UVD_JPEG_RB_WPTR: u32 = 0x4002;
const VCNIP_UVD_JPEG_RB_RPTR: u32 = 0x4003;
const VCNIP_UVD_JPEG_RB_SIZE: u32 = 0x4004;
const VCNIP_UVD_JPEG_INT_EN: u32 = 0x400a;
const VCNIP_UVD_JPEG_TIER_CNTL2: u32 = 0x400f;
const VCNIP_UVD_JPEG_OUTBUF_CNTL: u32 = 0x401c;
const VCNIP_UVD_JPEG_OUTBUF_WPTR: u32 = 0x401d;
const VCNIP_UVD_JPEG_OUTBUF_RPTR: u32 = 0x401e;
const VCNIP_UVD_JPEG_PITCH: u32 = 0x401f;
const VCNIP_UVD_JPEG_UV_PITCH: u32 = 0x4020;
const VCNIP_JPEG_DEC_Y_GFX10_TILING_SURFACE: u32 = 0x4024;
const VCNIP_JPEG_DEC_UV_GFX10_TILING_SURFACE: u32 = 0x4025;
const VCNIP_JPEG_DEC_ADDR_MODE: u32 = 0x4027;
const VCNIP_UVD_JPEG_INDEX: u32 = 0x402c;
const VCNIP_UVD_JPEG_DATA: u32 = 0x402d;
const VCNIP_UVD_JPEG_DEC_SOFT_RST: u32 = 0x402f;
const VCNIP_UVD_JRBC_IB_COND_RD_TIMER: u32 = 0x408e;
const VCNIP_UVD_JRBC_IB_REF_DATA: u32 = 0x408f;
const VCNIP_UVD_LMI_JPEG_READ_64BIT_BAR_LOW: u32 = 0x40e0;
const VCNIP_UVD_LMI_JPEG_READ_64BIT_BAR_HIGH: u32 = 0x40e1;
const VCNIP_UVD_LMI_JPEG_WRITE_64BIT_BAR_LOW: u32 = 0x40e2;
const VCNIP_UVD_LMI_JPEG_WRITE_64BIT_BAR_HIGH: u32 = 0x40e3;

pub fn packetJ(reg: u32, cond: u32, pkt_type: u32) u32 {
    return (reg & 0x3FFFF) | ((cond & 0xF) << 24) | ((pkt_type & 0xF) << 28);
}

pub const JpegInfo = struct {
    width: u32,
    height: u32,
    num_components: u8,
    is_baseline_yuv420: bool,
    is_baseline_gray: bool,
};

pub fn parseJpegHeader(data: []const u8) !JpegInfo {
    if (data.len < 4 or data[0] != 0xFF or data[1] != 0xD8) return error.InvalidJpeg;
    var i: usize = 2;
    while (i + 1 < data.len) {
        if (data[i] != 0xFF) {
            i += 1;
            continue;
        }
        while (i < data.len and data[i] == 0xFF) : (i += 1) {}
        if (i >= data.len) break;
        const marker = data[i];
        i += 1;

        if (marker == 0x00 or marker == 0x01 or (marker >= 0xD0 and marker <= 0xD8)) continue;
        if (marker == 0xD9 or marker == 0xDA) break; // EOI or SOS before SOF

        if (i + 2 > data.len) return error.TruncatedImage;
        const seg_len: usize = (@as(usize, data[i]) << 8) | @as(usize, data[i + 1]);
        if (seg_len < 2 or i + seg_len > data.len) return error.TruncatedImage;

        if (marker == 0xC0) {
            if (seg_len < 8) return error.InvalidJpeg;
            const precision = data[i + 2];
            const h: u32 = (@as(u32, data[i + 3]) << 8) | @as(u32, data[i + 4]);
            const w: u32 = (@as(u32, data[i + 5]) << 8) | @as(u32, data[i + 6]);
            const nc = data[i + 7];
            if (precision != 8 or w == 0 or h == 0 or (nc != 1 and nc != 3)) return error.UnsupportedJpeg;
            if (seg_len < 8 + @as(usize, nc) * 3) return error.InvalidJpeg;

            var yuv420 = false;
            var gray = false;
            if (nc == 1) {
                gray = true;
            } else {
                const s0 = data[i + 9];
                const s1 = data[i + 12];
                const s2 = data[i + 15];
                yuv420 = (s0 == 0x22 and s1 == 0x11 and s2 == 0x11);
            }
            return .{
                .width = w,
                .height = h,
                .num_components = nc,
                .is_baseline_yuv420 = yuv420,
                .is_baseline_gray = gray,
            };
        } else if (marker == 0xC1 or marker == 0xC2 or marker == 0xC3 or (marker >= 0xC5 and marker <= 0xCF and marker != 0xC4 and marker != 0xC8 and marker != 0xCC)) {
            return error.UnsupportedJpeg;
        }
        i += seg_len;
    }
    return error.InvalidJpeg;
}

fn findJpegFrameEnd(data: []const u8, soi: usize) ?usize {
    var i: usize = soi + 2;
    while (i < data.len) {
        if (data[i] != 0xFF) {
            i += 1;
            continue;
        }
        while (i < data.len and data[i] == 0xFF) i += 1;
        if (i >= data.len) return null;
        const m = data[i];
        i += 1;
        if (m == 0x00 or m == 0x01 or m == 0xD8 or (m >= 0xD0 and m <= 0xD7)) continue;
        if (m == 0xD9) return i;
        if (i + 2 > data.len) return null;
        const seg_len: usize = (@as(usize, data[i]) << 8) | @as(usize, data[i + 1]);
        if (seg_len < 2 or i + seg_len > data.len) return null;
        i += seg_len;
        if (m == 0xDA) {
            while (i < data.len) {
                if (data[i] != 0xFF) {
                    i += 1;
                    continue;
                }
                while (i + 1 < data.len and data[i + 1] == 0xFF) i += 1;
                if (i + 1 >= data.len) return null;
                const next_m = data[i + 1];
                if (next_m == 0x00 or (next_m >= 0xD0 and next_m <= 0xD7)) {
                    i += 2;
                    continue;
                }
                break;
            }
        }
    }
    return null;
}

/// Extracts individual JPEG frames from a concatenated MJPEG stream (`FF D8 ... FF D9`).
/// Skips EXIF/APPn/COM segments by length and byte-stuffed `FF 00` in entropy data.
pub fn splitMjpegFrames(allocator: std.mem.Allocator, data: []const u8, max_frames: usize) ![][]const u8 {
    var frames = std.ArrayList([]const u8).empty;
    errdefer frames.deinit(allocator);
    var pos: usize = 0;
    while (pos + 4 <= data.len and frames.items.len < max_frames) {
        const soi = std.mem.indexOfPos(u8, data, pos, "\xFF\xD8") orelse break;
        const end = findJpegFrameEnd(data, soi) orelse break;
        try frames.append(allocator, data[soi..end]);
        pos = end;
    }
    return try frames.toOwnedSlice(allocator);
}

pub const VcnProbeInfo = struct {
    drm_render_minor: u32 = 0,
    vcn_dec_major: u32 = 0,
    vcn_dec_minor: u32 = 0,
    vcn_dec_rings: u32 = 0,
    vcn_enc_major: u32 = 0,
    vcn_enc_minor: u32 = 0,
    vcn_enc_rings: u32 = 0,
    vcn_jpeg_major: u32 = 0,
    vcn_jpeg_minor: u32 = 0,
    vcn_jpeg_rings: u32 = 0,
    vcn_instances: u32 = 0,
    /// Raw AMDGPU_INFO_HW_IP_COUNT result (physical instances * rings/instance on Linux 6.12+);
    /// use `vcn_jpeg_rings` bitmask for submission ring selection.
    vcn_jpeg_ip_count: u32 = 0,
    ip_discovery_version: u32 = 0,

    /// VCN 4.0+ (RDNA 3) deprecates separate VCN_DEC rings and routes video decode
    /// through the unified VCN_ENC queue.
    pub fn isUnifiedQueue(self: *const VcnProbeInfo) bool {
        return self.vcn_dec_rings == 0 and self.vcn_enc_rings != 0;
    }

    /// Direct PACKETJ register offsets (0x4000..0x40e3) match across VCN 3.x (RDNA 2)
    /// and VCN 4.x (RDNA 3).
    pub fn hasHardwareJpeg(self: *const VcnProbeInfo) bool {
        return self.vcn_jpeg_rings != 0 and self.vcn_jpeg_major >= 3 and self.vcn_jpeg_major <= 4;
    }

    pub fn hasHardwareVideoDecode(self: *const VcnProbeInfo) bool {
        return self.vcn_dec_rings != 0 or self.isUnifiedQueue();
    }

    pub fn hasHardwareMedia(self: *const VcnProbeInfo) bool {
        return self.hasHardwareJpeg() or self.hasHardwareVideoDecode();
    }
};

fn queryHwIpCount(fd: linux.fd_t, ip_type: u32) !u32 {
    var count: u32 = 0;
    var req = std.mem.zeroes(DrmAmdgpuInfo);
    req.return_pointer = @intFromPtr(&count);
    req.return_size = @sizeOf(u32);
    req.query = AMDGPU_INFO_HW_IP_COUNT;
    req.u.query_hw_ip = .{
        .type = ip_type,
        .ip_instance = 0,
    };
    try drmIoctl(fd, DRM_IOCTL_AMDGPU_INFO, &req);
    return count;
}

fn drmIoctl(fd: linux.fd_t, req: u32, arg_ptr: anytype) !void {
    while (true) {
        const rc = linux.ioctl(fd, req, @intFromPtr(arg_ptr));
        switch (linux.errno(rc)) {
            .SUCCESS => return,
            .INTR, .AGAIN => continue,
            else => return error.IoctlFailed,
        }
    }
}

fn queryHwIp(fd: linux.fd_t, ip_type: u32) !DrmAmdgpuInfoHwIp {
    var out_ip = std.mem.zeroes(DrmAmdgpuInfoHwIp);
    var req = std.mem.zeroes(DrmAmdgpuInfo);
    req.return_pointer = @intFromPtr(&out_ip);
    req.return_size = @sizeOf(DrmAmdgpuInfoHwIp);
    req.query = AMDGPU_INFO_HW_IP_INFO;
    req.u.query_hw_ip = .{
        .type = ip_type,
        .ip_instance = 0,
    };
    try drmIoctl(fd, DRM_IOCTL_AMDGPU_INFO, &req);
    return out_ip;
}

const DevVaWindow = struct {
    va_offset: u64,
    va_max: u64,
    va_align: u64,
};

fn queryDevVaWindow(fd: linux.fd_t) !DevVaWindow {
    var dev_buf: [256]u8 = @splat(0);
    var req = std.mem.zeroes(DrmAmdgpuInfo);
    req.return_pointer = @intFromPtr(&dev_buf);
    req.return_size = dev_buf.len;
    req.query = AMDGPU_INFO_DEV_INFO;
    try drmIoctl(fd, DRM_IOCTL_AMDGPU_INFO, &req);

    const va_off = std.mem.readInt(u64, dev_buf[144..152], .little);
    const va_max = std.mem.readInt(u64, dev_buf[152..160], .little);
    const va_align_u32 = std.mem.readInt(u32, dev_buf[160..164], .little);
    return .{
        .va_offset = va_off,
        .va_max = va_max,
        .va_align = @max(@as(u64, va_align_u32), 65536),
    };
}

const DrmBo = struct {
    handle: u32,
    va: u64,
    size: usize,
};

pub const DecodedDmabuf = struct {
    dmabuf_fd: i32,
    drm_handle: u32,
    drm_va: u64,
    bo_size: usize,
    width: u32,
    height: u32,
    y_pitch: u32,
    uv_offset: u32,
    uv_pitch: u32,
    is_gray: bool,

    pub fn deinit(self: *DecodedDmabuf, vctx: *VcnContext) void {
        if (self.dmabuf_fd >= 0) {
            _ = linux.close(self.dmabuf_fd);
            self.dmabuf_fd = -1;
        }
        if (vctx.fd) |fd| {
            if (self.drm_handle != 0) {
                vctx.freeDrmBo(fd, .{ .handle = self.drm_handle, .va = self.drm_va, .size = self.bo_size });
                self.drm_handle = 0;
            }
        }
    }
};

const alignUp = util.common.alignUp;
const alignUpU64 = util.common.alignUpU64;

const VaRange = struct {
    va: u64,
    size: usize,
};

const JpegSurfaceLayout = struct {
    width: u32,
    height: u32,
    y_pitch: usize,
    uv_offset: usize,
    dst_bytes: usize,
    bsd_size: u32,
    is_gray: bool,

    fn fromInfo(info: JpegInfo, jpeg_len: usize) !JpegSurfaceLayout {
        if (!info.is_baseline_yuv420 and !info.is_baseline_gray) return error.UnsupportedJpeg;
        if (info.width == 0 or info.height == 0 or info.width > 16384 or info.height > 16384 or
            jpeg_len == 0 or jpeg_len > 64 * 1024 * 1024)
        {
            return error.UnsupportedJpeg;
        }
        const y_pitch: usize = alignUp(info.width, 256);
        const aligned_h: usize = alignUp(info.height, 16);
        const y_bytes: usize = y_pitch * aligned_h;
        const uv_offset: usize = if (info.is_baseline_gray) 0 else y_bytes;
        const uv_bytes: usize = if (info.is_baseline_gray) 0 else y_pitch * (aligned_h / 2);
        const dst_bytes: usize = alignUp(@max(y_bytes + uv_bytes, 4096), 4096);
        if (dst_bytes > 256 * 1024 * 1024) return error.UnsupportedJpeg;
        const bsd_size: u32 = @intCast(alignUp(jpeg_len, 128));
        return .{
            .width = info.width,
            .height = info.height,
            .y_pitch = y_pitch,
            .uv_offset = uv_offset,
            .dst_bytes = dst_bytes,
            .bsd_size = bsd_size,
            .is_gray = info.is_baseline_gray,
        };
    }
};

pub fn selectJpegRing(ring_mask: u32, seq: u32) u32 {
    if (ring_mask == 0) return 0;
    const active: u32 = @popCount(ring_mask);
    var target: u32 = seq % active;
    var rem: u32 = ring_mask;
    while (rem != 0) {
        const bit: u32 = @ctz(rem);
        if (target == 0) return bit;
        target -= 1;
        rem &= rem - 1;
    }
    return 0;
}

pub const VcnSlot = struct {
    bs_bo: DrmBo = .{ .handle = 0, .va = 0, .size = 0 },
    bs_cpu: ?[]u8 = null,
    ib_bo: DrmBo = .{ .handle = 0, .va = 0, .size = 0 },
    ib_cpu: ?[]u8 = null,
    dst_bo: DrmBo = .{ .handle = 0, .va = 0, .size = 0 },
    dmabuf_fd: i32 = -1,
    bo_list_handle: u32 = 0,
    pending_cs: u64 = 0,
    pending_ring: u32 = 0,
    has_pending_cs: bool = false,
    dst_generation: u64 = 0,
};

pub const DecodedFrameView = struct {
    dmabuf_fd: i32,
    bo_size: usize,
    dst_generation: u64,
    width: u32,
    height: u32,
    y_pitch: u32,
    uv_offset: u32,
    uv_pitch: u32,
    is_gray: bool,
};

pub const VcnContext = struct {
    probe: VcnProbeInfo,
    fd: ?linux.fd_t,
    ctx_id: u32 = 0,
    va_cursor: u64 = 0,
    va_max: u64 = 0,
    va_align: u64 = 65536,
    jpeg_ib_size_align: u32 = 16,
    next_jpeg_ring_seq: u32 = 0,
    free_vas: [32]VaRange = undefined,
    free_va_count: usize = 0,

    pub fn openForRenderMinor(allocator: std.mem.Allocator, drm_render_minor: u32) !VcnContext {
        if (drm_render_minor == 0) {
            return .{ .probe = .{}, .fd = null };
        }
        const path = try std.fmt.allocPrintSentinel(allocator, "/dev/dri/renderD{d}", .{drm_render_minor}, 0);
        defer allocator.free(path);

        const open_rc = linux.open(path.ptr, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        if (linux.errno(open_rc) != .SUCCESS) {
            return .{ .probe = .{ .drm_render_minor = drm_render_minor }, .fd = null };
        }
        const fd: linux.fd_t = @intCast(open_rc);
        errdefer _ = linux.close(fd);

        const dec_ip = queryHwIp(fd, AMDGPU_HW_IP_VCN_DEC) catch std.mem.zeroes(DrmAmdgpuInfoHwIp);
        const enc_ip = queryHwIp(fd, AMDGPU_HW_IP_VCN_ENC) catch std.mem.zeroes(DrmAmdgpuInfoHwIp);
        const jpeg_ip = queryHwIp(fd, AMDGPU_HW_IP_VCN_JPEG) catch std.mem.zeroes(DrmAmdgpuInfoHwIp);
        const dec_cnt = queryHwIpCount(fd, AMDGPU_HW_IP_VCN_DEC) catch 0;
        const enc_cnt = queryHwIpCount(fd, AMDGPU_HW_IP_VCN_ENC) catch 0;
        const jpeg_cnt = queryHwIpCount(fd, AMDGPU_HW_IP_VCN_JPEG) catch 0;

        const ip_disc = if (dec_ip.ip_discovery_version != 0)
            dec_ip.ip_discovery_version
        else if (enc_ip.ip_discovery_version != 0)
            enc_ip.ip_discovery_version
        else
            jpeg_ip.ip_discovery_version;

        const probe = VcnProbeInfo{
            .drm_render_minor = drm_render_minor,
            .vcn_dec_major = dec_ip.hw_ip_version_major,
            .vcn_dec_minor = dec_ip.hw_ip_version_minor,
            .vcn_dec_rings = dec_ip.available_rings,
            .vcn_enc_major = enc_ip.hw_ip_version_major,
            .vcn_enc_minor = enc_ip.hw_ip_version_minor,
            .vcn_enc_rings = enc_ip.available_rings,
            .vcn_jpeg_major = jpeg_ip.hw_ip_version_major,
            .vcn_jpeg_minor = jpeg_ip.hw_ip_version_minor,
            .vcn_jpeg_rings = jpeg_ip.available_rings,
            .vcn_instances = @max(dec_cnt, enc_cnt),
            .vcn_jpeg_ip_count = jpeg_cnt,
            .ip_discovery_version = ip_disc,
        };

        var ctx_id: u32 = 0;
        var va_cursor: u64 = 0;
        var va_max: u64 = 0;
        var va_align: u64 = 65536;
        if (probe.hasHardwareJpeg()) {
            var c_req = DrmAmdgpuCtx{ .in = .{ .op = AMDGPU_CTX_OP_ALLOC_CTX } };
            if (drmIoctl(fd, DRM_IOCTL_AMDGPU_CTX, &c_req)) |_| {
                ctx_id = c_req.out.alloc.ctx_id;
            } else |_| {}
            if (ctx_id != 0) {
                if (queryDevVaWindow(fd)) |win| {
                    va_align = win.va_align;
                    va_cursor = alignUpU64(@max(win.va_offset, 0x1000_0000), va_align);
                    va_max = win.va_max;
                } else |_| {
                    var free_req = DrmAmdgpuCtx{ .in = .{ .op = AMDGPU_CTX_OP_FREE_CTX, .ctx_id = ctx_id } };
                    _ = linux.ioctl(fd, DRM_IOCTL_AMDGPU_CTX, @intFromPtr(&free_req));
                    ctx_id = 0;
                }
            }
        }

        return .{
            .probe = probe,
            .fd = fd,
            .ctx_id = ctx_id,
            .va_cursor = va_cursor,
            .va_max = va_max,
            .va_align = va_align,
            .jpeg_ib_size_align = @max(jpeg_ip.ib_size_alignment, 16),
        };
    }

    pub fn hasHardwareJpeg(self: *const VcnContext) bool {
        return self.fd != null and self.ctx_id != 0 and self.va_max > self.va_cursor and self.probe.hasHardwareJpeg();
    }

    pub fn deinit(self: *VcnContext) void {
        if (self.fd) |fd| {
            if (self.ctx_id != 0) {
                var c_req = DrmAmdgpuCtx{ .in = .{ .op = AMDGPU_CTX_OP_FREE_CTX, .ctx_id = self.ctx_id } };
                _ = linux.ioctl(fd, DRM_IOCTL_AMDGPU_CTX, @intFromPtr(&c_req));
                self.ctx_id = 0;
            }
            _ = linux.close(fd);
        }
        self.fd = null;
    }

    fn allocDrmBo(self: *VcnContext, fd: linux.fd_t, raw_size: usize, domain: u64, flags: u64) !DrmBo {
        const bo_size = alignUp(@max(raw_size, 4096), 4096);
        var va: u64 = 0;
        var reused = false;
        for (0..self.free_va_count) |fi| {
            if (self.free_vas[fi].size == bo_size) {
                va = self.free_vas[fi].va;
                self.free_va_count -= 1;
                if (fi < self.free_va_count) {
                    self.free_vas[fi] = self.free_vas[self.free_va_count];
                }
                reused = true;
                break;
            }
        }
        if (!reused) {
            va = alignUpU64(self.va_cursor, self.va_align);
            if (self.va_max != 0 and va + bo_size > self.va_max) return error.OutOfMemory;
            self.va_cursor = va + alignUpU64(bo_size, self.va_align);
        }

        var gc = DrmAmdgpuGemCreate{
            .in = .{
                .bo_size = bo_size,
                .alignment = 4096,
                .domains = domain,
                .domain_flags = flags,
            },
        };
        try drmIoctl(fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &gc);
        const handle = gc.out.handle;
        errdefer {
            var cl = DrmGemClose{ .handle = handle };
            _ = linux.ioctl(fd, DRM_IOCTL_GEM_CLOSE, @intFromPtr(&cl));
        }

        var gva = DrmAmdgpuGemVa{
            .handle = handle,
            .operation = AMDGPU_VA_OP_MAP,
            .flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE,
            .va_address = va,
            .map_size = bo_size,
        };
        try drmIoctl(fd, DRM_IOCTL_AMDGPU_GEM_VA, &gva);
        return .{ .handle = handle, .va = va, .size = bo_size };
    }

    fn freeDrmBo(self: *VcnContext, fd: linux.fd_t, bo: DrmBo) void {
        var gva = DrmAmdgpuGemVa{
            .handle = bo.handle,
            .operation = AMDGPU_VA_OP_UNMAP,
            .flags = 0,
            .va_address = bo.va,
            .map_size = bo.size,
        };
        _ = linux.ioctl(fd, DRM_IOCTL_AMDGPU_GEM_VA, @intFromPtr(&gva));
        var cl = DrmGemClose{ .handle = bo.handle };
        _ = linux.ioctl(fd, DRM_IOCTL_GEM_CLOSE, @intFromPtr(&cl));

        if (bo.va + alignUpU64(bo.size, self.va_align) == self.va_cursor) {
            self.va_cursor = bo.va;
        } else if (self.free_va_count < self.free_vas.len) {
            self.free_vas[self.free_va_count] = .{ .va = bo.va, .size = bo.size };
            self.free_va_count += 1;
        }
    }

    fn mapCpuBo(_: *VcnContext, fd: linux.fd_t, bo: DrmBo) ![]u8 {
        var mm_req = DrmAmdgpuGemMmap{ .in = .{ .handle = bo.handle } };
        try drmIoctl(fd, DRM_IOCTL_AMDGPU_GEM_MMAP, &mm_req);
        const m_rc = linux.mmap(
            null,
            bo.size,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .SHARED },
            fd,
            @bitCast(mm_req.out.addr_ptr),
        );
        if (linux.errno(m_rc) != .SUCCESS) return error.MmapFailed;
        const ptr: [*]u8 = @ptrFromInt(m_rc);
        return ptr[0..bo.size];
    }

    fn createBoList(fd: linux.fd_t, handles: []const u32) !u32 {
        std.debug.assert(handles.len <= 8);
        var entries: [8]DrmAmdgpuBoListEntry = undefined;
        for (handles, 0..) |h, i| entries[i] = .{ .bo_handle = h };
        var bo_list_req = DrmAmdgpuBoList{
            .in = .{
                .operation = AMDGPU_BO_LIST_OP_CREATE,
                .bo_number = @intCast(handles.len),
                .bo_info_size = @sizeOf(DrmAmdgpuBoListEntry),
                .bo_info_ptr = @intFromPtr(&entries),
            },
        };
        try drmIoctl(fd, DRM_IOCTL_AMDGPU_BO_LIST, &bo_list_req);
        return bo_list_req.out.list_handle;
    }

    fn destroyBoListHandle(fd: linux.fd_t, list_handle: u32) void {
        if (list_handle == 0) return;
        var bl_free = DrmAmdgpuBoList{
            .in = .{
                .operation = AMDGPU_BO_LIST_OP_DESTROY,
                .list_handle = list_handle,
                .bo_number = 0,
                .bo_info_size = 0,
                .bo_info_ptr = 0,
            },
        };
        _ = linux.ioctl(fd, DRM_IOCTL_AMDGPU_BO_LIST, @intFromPtr(&bl_free));
    }

    fn exportPrimeDmabuf(fd: linux.fd_t, bo_handle: u32) !i32 {
        var prime_req = DrmPrimeHandle{
            .handle = bo_handle,
            .flags = 0x80002, // DRM_CLOEXEC | DRM_RDWR
            .fd = -1,
        };
        try drmIoctl(fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime_req);
        if (prime_req.fd < 0) return error.IoctlFailed;
        return prime_req.fd;
    }

    fn stageBitstream(bs_cpu: []u8, jpeg_bytes: []const u8, bsd_size: u32) void {
        @memcpy(bs_cpu[0..jpeg_bytes.len], jpeg_bytes);
        if (bsd_size > jpeg_bytes.len) @memset(bs_cpu[jpeg_bytes.len..bsd_size], 0);
    }

    fn emitJpegIb(
        ib_u32: [*]u32,
        bs_va: u64,
        bsd_size: u32,
        dst_va: u64,
        y_pitch_u: usize,
        uv_off_u: usize,
        ib_size_align: u32,
    ) usize {
        var n: usize = 0;
        const emit = struct {
            inline fn reg(dst: [*]u32, idx: *usize, r: u32, cond: u32, tp: u32, val: u32) void {
                dst[idx.*] = packetJ(r, cond, tp);
                dst[idx.* + 1] = val;
                idx.* += 2;
            }
        }.reg;

        // Bitstream direct command sequence (VCN 3.0 / 4.0 PACKETJ)
        emit(ib_u32, &n, VCNIP_UVD_JPEG_DEC_SOFT_RST, 0, 0, 1);
        emit(ib_u32, &n, VCNIP_UVD_JRBC_IB_COND_RD_TIMER, 0, 0, 0x01400200);
        emit(ib_u32, &n, VCNIP_UVD_JRBC_IB_REF_DATA, 0, 0, 1 << 16);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_DEC_SOFT_RST, 3, 3, 1 << 16);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_DEC_SOFT_RST, 0, 0, 0);
        emit(ib_u32, &n, VCNIP_UVD_JRBC_IB_REF_DATA, 0, 0, 0);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_DEC_SOFT_RST, 3, 3, 1 << 16);

        emit(ib_u32, &n, VCNIP_UVD_LMI_JPEG_READ_64BIT_BAR_HIGH, 0, 0, @intCast(bs_va >> 32));
        emit(ib_u32, &n, VCNIP_UVD_LMI_JPEG_READ_64BIT_BAR_LOW, 0, 0, @truncate(bs_va));
        emit(ib_u32, &n, VCNIP_UVD_JPEG_RB_BASE, 0, 0, 0);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_RB_SIZE, 0, 0, 0xFFFFFFF0);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_RB_WPTR, 0, 0, bsd_size >> 2);

        // Target direct command sequence (linear NV12/Y8 VRAM surface)
        const y_pitch_q: u32 = @intCast(y_pitch_u >> 4);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_PITCH, 0, 0, y_pitch_q);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_UV_PITCH, 0, 0, y_pitch_q);
        emit(ib_u32, &n, VCNIP_JPEG_DEC_ADDR_MODE, 0, 0, 0);
        emit(ib_u32, &n, VCNIP_JPEG_DEC_Y_GFX10_TILING_SURFACE, 0, 0, 0);
        emit(ib_u32, &n, VCNIP_JPEG_DEC_UV_GFX10_TILING_SURFACE, 0, 0, 0);

        emit(ib_u32, &n, VCNIP_UVD_LMI_JPEG_WRITE_64BIT_BAR_HIGH, 0, 0, @intCast(dst_va >> 32));
        emit(ib_u32, &n, VCNIP_UVD_LMI_JPEG_WRITE_64BIT_BAR_LOW, 0, 0, @truncate(dst_va));
        emit(ib_u32, &n, VCNIP_UVD_JPEG_INDEX, 0, 0, 0);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_DATA, 0, 0, 0);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_INDEX, 0, 0, 1);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_DATA, 0, 0, @intCast(uv_off_u));
        emit(ib_u32, &n, VCNIP_UVD_JPEG_TIER_CNTL2, 0, 0, 0);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_OUTBUF_RPTR, 0, 0, 0);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_OUTBUF_CNTL, 0, 0, 0x000014c7);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_INT_EN, 0, 0, 0xFFFFFFFE);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_CNTL, 0, 0, 0x6);

        // Wait for JBSI fetch done & outbuf idle, then stop engine
        emit(ib_u32, &n, VCNIP_UVD_JRBC_IB_REF_DATA, 0, 0, bsd_size >> 2);
        emit(ib_u32, &n, VCNIP_UVD_JRBC_IB_COND_RD_TIMER, 0, 0, 0x01400200);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_RB_RPTR, 3, 3, 0xFFFFFFFF);
        emit(ib_u32, &n, VCNIP_UVD_JRBC_IB_REF_DATA, 0, 0, 0xFFFFFFFF);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_OUTBUF_WPTR, 3, 3, 0x00000001);
        emit(ib_u32, &n, VCNIP_UVD_JPEG_CNTL, 0, 0, 0x4);

        // Each reg() emits 2 dwords, so round dw_align up to a multiple of 2.
        const dw_align: usize = alignUp(@max(@as(usize, ib_size_align), 16), 2);
        while ((n % dw_align) != 0) {
            emit(ib_u32, &n, 0, 0, 6, 0); // TYPE6 NOP pair
        }
        std.debug.assert(n <= 1024);
        asm volatile ("sfence" ::: .{ .memory = true });
        return n;
    }

    fn nextJpegRing(self: *VcnContext) u32 {
        const ring = selectJpegRing(self.probe.vcn_jpeg_rings, self.next_jpeg_ring_seq);
        self.next_jpeg_ring_seq +%= 1;
        return ring;
    }

    fn submitJpegCs(
        self: *const VcnContext,
        fd: linux.fd_t,
        bo_list_handle: u32,
        ib_va: u64,
        ib_dwords: usize,
        ring: u32,
    ) !u64 {
        var ib_chunk = DrmAmdgpuCsChunkIb{
            .va_start = ib_va,
            .ib_bytes = @intCast(ib_dwords * @sizeOf(u32)),
            .ip_type = AMDGPU_HW_IP_VCN_JPEG,
            .ip_instance = 0,
            .ring = ring,
        };
        const chunk = DrmAmdgpuCsChunk{
            .chunk_id = AMDGPU_CHUNK_ID_IB,
            .length_dw = @sizeOf(DrmAmdgpuCsChunkIb) / @sizeOf(u32),
            .chunk_data = @intFromPtr(&ib_chunk),
        };
        var chunk_ptrs = [_]u64{@intFromPtr(&chunk)};
        var cs_req = DrmAmdgpuCs{
            .in = .{
                .ctx_id = self.ctx_id,
                .bo_list_handle = bo_list_handle,
                .num_chunks = 1,
                .chunks = @intFromPtr(&chunk_ptrs),
            },
        };
        try drmIoctl(fd, DRM_IOCTL_AMDGPU_CS, &cs_req);
        return cs_req.out.handle;
    }

    fn waitJpegCs(self: *const VcnContext, fd: linux.fd_t, cs_handle: u64, ring: u32) !void {
        var now_ts: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &now_ts);
        const now_ns: u64 = @intCast(@as(i128, now_ts.sec) * 1_000_000_000 + now_ts.nsec);
        var wait_req = DrmAmdgpuWaitCs{
            .in = .{
                .handle = cs_handle,
                .timeout = now_ns + 5_000_000_000,
                .ip_type = AMDGPU_HW_IP_VCN_JPEG,
                .ip_instance = 0,
                .ring = ring,
                .ctx_id = self.ctx_id,
            },
        };
        try drmIoctl(fd, DRM_IOCTL_AMDGPU_WAIT_CS, &wait_req);
        if (wait_req.out.status != 0) return error.Timeout;
    }

    pub fn deinitSlot(self: *VcnContext, slot: *VcnSlot) void {
        if (slot.has_pending_cs) {
            self.waitSlot(slot) catch {};
            slot.has_pending_cs = false;
        }
        if (self.fd) |fd| {
            destroyBoListHandle(fd, slot.bo_list_handle);
        }
        slot.bo_list_handle = 0;
        if (slot.dmabuf_fd >= 0) {
            _ = linux.close(slot.dmabuf_fd);
            slot.dmabuf_fd = -1;
        }
        if (slot.bs_cpu) |cpu| {
            _ = linux.munmap(cpu.ptr, cpu.len);
            slot.bs_cpu = null;
        }
        if (slot.ib_cpu) |cpu| {
            _ = linux.munmap(cpu.ptr, cpu.len);
            slot.ib_cpu = null;
        }
        if (self.fd) |fd| {
            if (slot.ib_bo.handle != 0) self.freeDrmBo(fd, slot.ib_bo);
            if (slot.bs_bo.handle != 0) self.freeDrmBo(fd, slot.bs_bo);
            if (slot.dst_bo.handle != 0) self.freeDrmBo(fd, slot.dst_bo);
        }
        slot.* = .{};
    }

    fn ensureSlotCapacity(
        self: *VcnContext,
        fd: linux.fd_t,
        slot: *VcnSlot,
        bsd_size: usize,
        dst_bytes: usize,
    ) !void {
        var list_dirty = (slot.bo_list_handle == 0);

        if (slot.ib_bo.handle == 0) {
            const ib_bo = try self.allocDrmBo(fd, 4096, AMDGPU_GEM_DOMAIN_GTT, AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED);
            errdefer self.freeDrmBo(fd, ib_bo);
            slot.ib_cpu = try self.mapCpuBo(fd, ib_bo);
            slot.ib_bo = ib_bo;
            list_dirty = true;
        }

        if (slot.bs_bo.size < bsd_size) {
            destroyBoListHandle(fd, slot.bo_list_handle);
            slot.bo_list_handle = 0;
            const old_bs_sz = slot.bs_bo.size;
            if (slot.bs_cpu) |cpu| {
                _ = linux.munmap(cpu.ptr, cpu.len);
                slot.bs_cpu = null;
            }
            if (slot.bs_bo.handle != 0) {
                self.freeDrmBo(fd, slot.bs_bo);
                slot.bs_bo = .{ .handle = 0, .va = 0, .size = 0 };
            }
            const new_bs_sz = alignUp(@max(bsd_size, @max(old_bs_sz * 2, 256 * 1024)), 4096);
            const bs_bo = try self.allocDrmBo(fd, new_bs_sz, AMDGPU_GEM_DOMAIN_GTT, AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED);
            errdefer self.freeDrmBo(fd, bs_bo);
            slot.bs_cpu = try self.mapCpuBo(fd, bs_bo);
            slot.bs_bo = bs_bo;
            list_dirty = true;
        }

        if (slot.dst_bo.size < dst_bytes) {
            destroyBoListHandle(fd, slot.bo_list_handle);
            slot.bo_list_handle = 0;
            const old_dst_sz = slot.dst_bo.size;
            if (slot.dmabuf_fd >= 0) {
                _ = linux.close(slot.dmabuf_fd);
                slot.dmabuf_fd = -1;
            }
            if (slot.dst_bo.handle != 0) {
                self.freeDrmBo(fd, slot.dst_bo);
                slot.dst_bo = .{ .handle = 0, .va = 0, .size = 0 };
            }
            const new_dst_sz = alignUp(@max(dst_bytes, @max(old_dst_sz * 2, 4 * 1024 * 1024)), 65536);
            const dst_bo = try self.allocDrmBo(fd, new_dst_sz, AMDGPU_GEM_DOMAIN_VRAM, AMDGPU_GEM_CREATE_VRAM_CLEARED);
            errdefer self.freeDrmBo(fd, dst_bo);
            slot.dmabuf_fd = try exportPrimeDmabuf(fd, dst_bo.handle);
            slot.dst_bo = dst_bo;
            slot.dst_generation += 1;
            list_dirty = true;
        }

        if (list_dirty) {
            destroyBoListHandle(fd, slot.bo_list_handle);
            slot.bo_list_handle = 0;
            slot.bo_list_handle = try createBoList(fd, &.{
                slot.ib_bo.handle,
                slot.bs_bo.handle,
                slot.dst_bo.handle,
            });
        }
    }

    pub fn submitJpegToSlot(self: *VcnContext, slot: *VcnSlot, jpeg_bytes: []const u8) !DecodedFrameView {
        const fd = self.fd orelse return error.Unsupported;
        if (!self.probe.hasHardwareJpeg() or self.ctx_id == 0) return error.Unsupported;
        if (slot.has_pending_cs) {
            try self.waitSlot(slot);
        }

        const info = try parseJpegHeader(jpeg_bytes);
        const lay = try JpegSurfaceLayout.fromInfo(info, jpeg_bytes.len);

        try self.ensureSlotCapacity(fd, slot, @max(@as(usize, lay.bsd_size), 4096), lay.dst_bytes);

        const bs_cpu = slot.bs_cpu orelse return error.MmapFailed;
        stageBitstream(bs_cpu, jpeg_bytes, lay.bsd_size);

        const ib_cpu = slot.ib_cpu orelse return error.MmapFailed;
        const ib_u32: [*]u32 = @ptrCast(@alignCast(ib_cpu.ptr));
        const ib_dwords = emitJpegIb(
            ib_u32,
            slot.bs_bo.va,
            lay.bsd_size,
            slot.dst_bo.va,
            lay.y_pitch,
            lay.uv_offset,
            self.jpeg_ib_size_align,
        );

        const ring = self.nextJpegRing();
        slot.pending_cs = try self.submitJpegCs(fd, slot.bo_list_handle, slot.ib_bo.va, ib_dwords, ring);
        slot.pending_ring = ring;
        slot.has_pending_cs = true;

        return .{
            .dmabuf_fd = slot.dmabuf_fd,
            .bo_size = slot.dst_bo.size,
            .dst_generation = slot.dst_generation,
            .width = lay.width,
            .height = lay.height,
            .y_pitch = @intCast(lay.y_pitch),
            .uv_offset = @intCast(lay.uv_offset),
            .uv_pitch = @intCast(lay.y_pitch),
            .is_gray = lay.is_gray,
        };
    }

    pub fn waitSlot(self: *VcnContext, slot: *VcnSlot) !void {
        if (!slot.has_pending_cs) return;
        const fd = self.fd orelse {
            slot.has_pending_cs = false;
            return error.Unsupported;
        };
        try self.waitJpegCs(fd, slot.pending_cs, slot.pending_ring);
        slot.has_pending_cs = false;
    }

    pub fn decodeJpegToDmabuf(self: *VcnContext, jpeg_bytes: []const u8) !DecodedDmabuf {
        const fd = self.fd orelse return error.Unsupported;
        if (!self.probe.hasHardwareJpeg() or self.ctx_id == 0) return error.Unsupported;

        const info = try parseJpegHeader(jpeg_bytes);
        const lay = try JpegSurfaceLayout.fromInfo(info, jpeg_bytes.len);

        const bs_bo = try self.allocDrmBo(fd, @max(@as(usize, lay.bsd_size), 4096), AMDGPU_GEM_DOMAIN_GTT, AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED);
        defer self.freeDrmBo(fd, bs_bo);
        {
            const bs_cpu = try self.mapCpuBo(fd, bs_bo);
            defer _ = linux.munmap(bs_cpu.ptr, bs_cpu.len);
            stageBitstream(bs_cpu, jpeg_bytes, lay.bsd_size);
        }

        const dst_bo = try self.allocDrmBo(fd, lay.dst_bytes, AMDGPU_GEM_DOMAIN_VRAM, AMDGPU_GEM_CREATE_VRAM_CLEARED);
        errdefer self.freeDrmBo(fd, dst_bo);

        const ib_bo = try self.allocDrmBo(fd, 4096, AMDGPU_GEM_DOMAIN_GTT, AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED);
        defer self.freeDrmBo(fd, ib_bo);

        var ib_dwords: usize = 0;
        {
            const ib_cpu = try self.mapCpuBo(fd, ib_bo);
            defer _ = linux.munmap(ib_cpu.ptr, ib_cpu.len);
            const ib_u32: [*]u32 = @ptrCast(@alignCast(ib_cpu.ptr));
            ib_dwords = emitJpegIb(
                ib_u32,
                bs_bo.va,
                lay.bsd_size,
                dst_bo.va,
                lay.y_pitch,
                lay.uv_offset,
                self.jpeg_ib_size_align,
            );
        }

        const list_handle = try createBoList(fd, &.{ ib_bo.handle, bs_bo.handle, dst_bo.handle });
        defer destroyBoListHandle(fd, list_handle);

        const ring = self.nextJpegRing();
        const cs_handle = try self.submitJpegCs(fd, list_handle, ib_bo.va, ib_dwords, ring);
        try self.waitJpegCs(fd, cs_handle, ring);

        const dmabuf_fd = try exportPrimeDmabuf(fd, dst_bo.handle);

        return .{
            .dmabuf_fd = dmabuf_fd,
            .drm_handle = dst_bo.handle,
            .drm_va = dst_bo.va,
            .bo_size = dst_bo.size,
            .width = lay.width,
            .height = lay.height,
            .y_pitch = @intCast(lay.y_pitch),
            .uv_offset = @intCast(lay.uv_offset),
            .uv_pitch = @intCast(lay.y_pitch),
            .is_gray = lay.is_gray,
        };
    }
};

/// Standard 64x64 baseline YCbCr 4:2:0 JFIF test image (Red/Green/Blue/White quadrants).
pub const TEST_JPEG_64X64 = [_]u8{
    0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
    0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02,
    0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02, 0x02, 0x05, 0x04,
    0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06, 0x07, 0x09, 0x08, 0x06,
    0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0b, 0x08, 0x09, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x06, 0x08,
    0x0b, 0x0c, 0x0b, 0x0a, 0x0c, 0x09, 0x0a, 0x0a, 0x0a, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x02, 0x02,
    0x02, 0x02, 0x02, 0x02, 0x05, 0x03, 0x03, 0x05, 0x0a, 0x07, 0x06, 0x07, 0x0a, 0x0a, 0x0a, 0x0a,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0xff, 0xc0,
    0x00, 0x11, 0x08, 0x00, 0x40, 0x00, 0x40, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11,
    0x01, 0xff, 0xc4, 0x00, 0x1f, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09,
    0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05,
    0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7d, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
    0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23,
    0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17,
    0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a,
    0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a,
    0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
    0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
    0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7,
    0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5,
    0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1,
    0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xc4, 0x00, 0x1f, 0x01, 0x00, 0x03,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
    0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x11, 0x00,
    0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77, 0x00,
    0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13,
    0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15,
    0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27,
    0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88,
    0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6,
    0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4,
    0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9,
    0xfa, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0xf8,
    0xbe, 0x8a, 0x28, 0xaf, 0xe5, 0x33, 0xfd, 0xfc, 0x0a, 0x28, 0xa2, 0x80, 0x3f, 0x4a, 0x28, 0xa2,
    0x8a, 0xfe, 0x5b, 0x3f, 0xe1, 0x5c, 0x28, 0xa2, 0x8a, 0x00, 0xfc, 0xd7, 0xa2, 0x8a, 0x2b, 0xfa,
    0x90, 0xff, 0x00, 0xba, 0x80, 0xa2, 0x8a, 0x28, 0x03, 0xf4, 0xa2, 0x8a, 0x28, 0xaf, 0xe5, 0xb3,
    0xfe, 0x15, 0xc2, 0x8a, 0x28, 0xa0, 0x0f, 0xc1, 0xba, 0x28, 0xa2, 0xbf, 0xed, 0x30, 0xff, 0x00,
    0x56, 0x02, 0x8a, 0x28, 0xa0, 0x0f, 0xee, 0x22, 0x8a, 0x28, 0xaf, 0xf0, 0x0c, 0xfd, 0x50, 0x28,
    0xa2, 0x8a, 0x00, 0xfe, 0x1d, 0xe8, 0xa2, 0x8a, 0xff, 0x00, 0x7f, 0x0f, 0xca, 0xc2, 0x8a, 0x28,
    0xa0, 0x0f, 0xee, 0x22, 0x8a, 0x28, 0xaf, 0xf0, 0x0c, 0xfd, 0x50, 0x28, 0xa2, 0x8a, 0x00, 0xff,
    0xd9,
};

pub const TEST_JPEG_GRAY_64X64 = [_]u8{
    0xFF, 0xD8,
    0xFF, 0xDB,
    0x00, 0x43,
    0x00,
} ++ @as([64]u8, @splat(1)) ++ [_]u8{
    0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x40, 0x00, 0x40, 0x01, 0x01, 0x11, 0x00,
    0xFF, 0xC4, 0x00, 0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0A, 0xFF, 0xC4, 0x00,
    0x14, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00,
    0x00, 0x3F, 0x00, 0xA4,
} ++ @as([16]u8, @splat(0)) ++ [_]u8{
    0x1F,
    0xFF,
    0xD9,
};

const JpegBitWriter = struct {
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    bit_buf: u64 = 0,
    bit_len: u6 = 0,

    fn writeBits(self: *JpegBitWriter, code: u32, len: u5) !void {
        if (len == 0) return;
        self.bit_buf = (self.bit_buf << len) | @as(u64, code & ((@as(u32, 1) << len) - 1));
        self.bit_len += len;
        while (self.bit_len >= 8) {
            self.bit_len -= 8;
            const byte: u8 = @intCast((self.bit_buf >> self.bit_len) & 0xFF);
            try self.buf.append(self.allocator, byte);
            if (byte == 0xFF) try self.buf.append(self.allocator, 0x00);
        }
    }

    fn flush(self: *JpegBitWriter) !void {
        if (self.bit_len > 0) {
            const pad: u5 = @intCast(8 - @as(u8, self.bit_len));
            try self.writeBits((@as(u32, 1) << pad) - 1, pad);
        }
    }
};

fn encodeJpegDcDiff(bw: *JpegBitWriter, diff: i32, is_chroma: bool) !void {
    const dc_l_codes = [_]u32{ 0b0, 0b10, 0b11, 0b100, 0b101, 0b110, 0b1110, 0b11110, 0b111110, 0b1111110, 0b11111110, 0b111111110 };
    const dc_l_lens = [_]u5{ 2, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9 };
    const dc_c_codes = [_]u32{ 0b0, 0b1, 0b10, 0b110, 0b1110, 0b11110, 0b111110, 0b1111110, 0b11111110, 0b111111110, 0b1111111110, 0b11111111110 };
    const dc_c_lens = [_]u5{ 2, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };

    const abs_v: u32 = @abs(diff);
    const cat: u5 = if (abs_v == 0) 0 else @intCast(32 - @clz(abs_v));
    if (cat >= 12) return error.InvalidJpeg;
    if (is_chroma) {
        try bw.writeBits(dc_c_codes[cat], dc_c_lens[cat]);
    } else {
        try bw.writeBits(dc_l_codes[cat], dc_l_lens[cat]);
    }
    if (cat > 0) {
        const extra: u32 = if (diff > 0) @intCast(diff) else @intCast(diff + (@as(i32, 1) << cat) - 1);
        try bw.writeBits(extra, cat);
    }
}

pub const QuadrantPaletteEntry = struct {
    rgb: [3]u8,
    dc_y: i32,
    dc_cb: i32,
    dc_cr: i32,
};

pub const QUADRANT_PALETTE = [4]QuadrantPaletteEntry{
    .{ .rgb = .{ 255, 0, 0 }, .dc_y = -208, .dc_cb = -172, .dc_cr = 508 }, // Red
    .{ .rgb = .{ 0, 255, 0 }, .dc_y = 88, .dc_cb = -336, .dc_cr = -428 }, // Green
    .{ .rgb = .{ 0, 0, 255 }, .dc_y = -396, .dc_cb = 508, .dc_cr = -84 }, // Blue
    .{ .rgb = .{ 255, 255, 255 }, .dc_y = 508, .dc_cb = 0, .dc_cr = 0 }, // White
};

pub fn quadrantColorIndex(variant: u8, right: bool, bottom: bool) usize {
    const q: u8 = (@as(u8, @intFromBool(bottom)) << 1) | @intFromBool(right);
    return (variant + q) & 3;
}

/// Generates a compliant baseline 4:2:0 JFIF JPEG of any dimension >= 16x16 with
/// deterministic Red/Green/Blue/White quadrant permutations keyed by `variant`.
pub fn generateTestJpeg420(allocator: std.mem.Allocator, width: u32, height: u32, variant: u8) ![]u8 {
    if (width == 0 or height == 0 or width > 65535 or height > 65535) return error.InvalidArgs;
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);

    // Reuse verified SOI + APP0 + DQT0(q0=2) + DQT1(q0=2) header bytes from TEST_JPEG_64X64[0..158]
    try out.appendSlice(allocator, TEST_JPEG_64X64[0..158]);
    // Emit SOF0 for baseline YCbCr 4:2:0 at requested dimensions
    const sof0 = [_]u8{
        0xFF,                           0xC0,                    0x00,                          0x11,                   0x08,
        @intCast((height >> 8) & 0xFF), @intCast(height & 0xFF), @intCast((width >> 8) & 0xFF), @intCast(width & 0xFF), 0x03,
        0x01,                           0x22,                    0x00,                          0x02,                   0x11,
        0x01,                           0x03,                    0x11,                          0x01,
    };
    try out.appendSlice(allocator, &sof0);
    // Reuse verified 4 DHT segments + SOS header from TEST_JPEG_64X64[177..623]
    try out.appendSlice(allocator, TEST_JPEG_64X64[177..623]);

    var bw = JpegBitWriter{ .allocator = allocator, .buf = &out };
    const mcu_cols = (width + 15) / 16;
    const mcu_rows = (height + 15) / 16;
    const half_w = width / 2;
    const half_h = height / 2;

    var prev_y: i32 = 0;
    var prev_cb: i32 = 0;
    var prev_cr: i32 = 0;

    for (0..mcu_rows) |my| {
        const y_base = @as(u32, @intCast(my)) * 16;
        const mcu_bot = (y_base + 8) >= half_h;
        for (0..mcu_cols) |mx| {
            const x_base = @as(u32, @intCast(mx)) * 16;
            const mcu_right = (x_base + 8) >= half_w;

            // 4 Y 8x8 blocks (raster: TL, TR, BL, BR inside 16x16 MCU)
            for (0..2) |sy| {
                const sb_bot = (y_base + @as(u32, @intCast(sy)) * 8 + 4) >= half_h;
                for (0..2) |sx| {
                    const sb_right = (x_base + @as(u32, @intCast(sx)) * 8 + 4) >= half_w;
                    const p = QUADRANT_PALETTE[quadrantColorIndex(variant, sb_right, sb_bot)];
                    try encodeJpegDcDiff(&bw, p.dc_y - prev_y, false);
                    prev_y = p.dc_y;
                    try bw.writeBits(0b1010, 4); // AC_L EOB (0x00)
                }
            }

            // Cb + Cr 8x8 blocks for this 16x16 MCU
            const mc = QUADRANT_PALETTE[quadrantColorIndex(variant, mcu_right, mcu_bot)];
            try encodeJpegDcDiff(&bw, mc.dc_cb - prev_cb, true);
            prev_cb = mc.dc_cb;
            try bw.writeBits(0b00, 2); // AC_C EOB (0x00)

            try encodeJpegDcDiff(&bw, mc.dc_cr - prev_cr, true);
            prev_cr = mc.dc_cr;
            try bw.writeBits(0b00, 2); // AC_C EOB (0x00)
        }
    }
    try bw.flush();
    try out.appendSlice(allocator, &.{ 0xFF, 0xD9 });
    return try out.toOwnedSlice(allocator);
}

/// Generates matching RGB24 buffer for `generateTestJpeg420` quadrants.
pub fn generateTestRgbQuadrants(allocator: std.mem.Allocator, width: u32, height: u32, variant: u8) ![]u8 {
    const rgb = try allocator.alloc(u8, @as(usize, width) * height * 3);
    const half_w = width / 2;
    const half_h = height / 2;
    for (0..height) |py| {
        const bot = py >= half_h;
        for (0..width) |px| {
            const right = px >= half_w;
            const c = QUADRANT_PALETTE[quadrantColorIndex(variant, right, bot)].rgb;
            const off = (py * width + px) * 3;
            rgb[off + 0] = c[0];
            rgb[off + 1] = c[1];
            rgb[off + 2] = c[2];
        }
    }
    return rgb;
}

test "DRM AMDGPU VCN ioctl struct sizes, JPEG parser, MJPEG splitter, PACKETJ, and JPEG generator" {
    const allocator = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(DrmAmdgpuInfo));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(DrmAmdgpuInfoHwIp));
    try std.testing.expectEqual(@as(u32, 0xc0206440), DRM_IOCTL_AMDGPU_GEM_CREATE);
    try std.testing.expectEqual(@as(u32, 0xc0186444), DRM_IOCTL_AMDGPU_CS);
    try std.testing.expectEqual(@as(u32, 0x40406448), DRM_IOCTL_AMDGPU_GEM_VA);
    try std.testing.expectEqual(@as(u32, 0xc00c642d), DRM_IOCTL_PRIME_HANDLE_TO_FD);

    const jinfo = try parseJpegHeader(&TEST_JPEG_64X64);
    try std.testing.expectEqual(@as(u32, 64), jinfo.width);
    try std.testing.expectEqual(@as(u32, 64), jinfo.height);
    try std.testing.expect(jinfo.is_baseline_yuv420);

    // Concatenated 2-frame MJPEG extraction
    const two = try std.mem.concat(allocator, u8, &.{ &TEST_JPEG_64X64, &TEST_JPEG_64X64 });
    defer allocator.free(two);
    const frames = try splitMjpegFrames(allocator, two, 8);
    defer allocator.free(frames);
    try std.testing.expectEqual(@as(usize, 2), frames.len);
    try std.testing.expectEqual(TEST_JPEG_64X64.len, frames[0].len);
    try std.testing.expectEqual(@as(u32, 0x30004000), packetJ(VCNIP_UVD_JPEG_CNTL, 0, 3));

    // Multi-resolution baseline JPEG generator (640x640 and 1920x1080)
    const j640 = try generateTestJpeg420(allocator, 640, 640, 1);
    defer allocator.free(j640);
    const info640 = try parseJpegHeader(j640);
    try std.testing.expectEqual(@as(u32, 640), info640.width);
    try std.testing.expectEqual(@as(u32, 640), info640.height);
    try std.testing.expect(info640.is_baseline_yuv420);

    const j1080 = try generateTestJpeg420(allocator, 1920, 1080, 2);
    defer allocator.free(j1080);
    const info1080 = try parseJpegHeader(j1080);
    try std.testing.expectEqual(@as(u32, 1920), info1080.width);
    try std.testing.expectEqual(@as(u32, 1080), info1080.height);
    try std.testing.expect(info1080.is_baseline_yuv420);

    const rgb64 = try generateTestRgbQuadrants(allocator, 64, 64, 0);
    defer allocator.free(rgb64);
    try std.testing.expectEqual(@as(usize, 64 * 64 * 3), rgb64.len);

    // VCN 3.0 (gfx1030 separate dec/enc + jpeg) vs VCN 4.0 (gfx1100 unified enc queue + jpeg)
    const vcn3 = VcnProbeInfo{
        .drm_render_minor = 128,
        .vcn_dec_major = 3,
        .vcn_dec_rings = 0x1,
        .vcn_enc_major = 3,
        .vcn_enc_rings = 0x3,
        .vcn_jpeg_major = 3,
        .vcn_jpeg_rings = 0x1,
        .vcn_instances = 2,
        .vcn_jpeg_ip_count = 1,
    };
    try std.testing.expect(!vcn3.isUnifiedQueue());
    try std.testing.expect(vcn3.hasHardwareJpeg());
    try std.testing.expect(vcn3.hasHardwareVideoDecode());
    try std.testing.expect(vcn3.hasHardwareMedia());

    const vcn4 = VcnProbeInfo{
        .drm_render_minor = 128,
        .vcn_dec_major = 4,
        .vcn_dec_rings = 0x0,
        .vcn_enc_major = 4,
        .vcn_enc_rings = 0x1,
        .vcn_jpeg_major = 4,
        .vcn_jpeg_rings = 0x1,
        .vcn_instances = 2,
        .vcn_jpeg_ip_count = 1,
    };
    try std.testing.expect(vcn4.isUnifiedQueue());
    try std.testing.expect(vcn4.hasHardwareJpeg());
    try std.testing.expect(vcn4.hasHardwareVideoDecode());
    try std.testing.expect(vcn4.hasHardwareMedia());

    const vcn_future = VcnProbeInfo{ .vcn_jpeg_major = 5, .vcn_jpeg_rings = 0x1 };
    try std.testing.expect(!vcn_future.hasHardwareJpeg());
    try std.testing.expect(!(VcnProbeInfo{}).hasHardwareMedia());

    // JPEG ring selection across masks
    try std.testing.expectEqual(@as(u32, 0), selectJpegRing(0x1, 0));
    try std.testing.expectEqual(@as(u32, 0), selectJpegRing(0x1, 5));
    try std.testing.expectEqual(@as(u32, 2), selectJpegRing(0x4, 3));
    try std.testing.expectEqual(@as(u32, 0), selectJpegRing(0x5, 0));
    try std.testing.expectEqual(@as(u32, 2), selectJpegRing(0x5, 1));
    try std.testing.expectEqual(@as(u32, 0), selectJpegRing(0x5, 2));

    // IB alignment for VCN 3.0 (16 dw -> 80) and VCN 4.0 (64 dw -> 128) and defensive odd alignment
    var ib_buf: [1024]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 80), VcnContext.emitJpegIb(&ib_buf, 0x1000_0000, 1024, 0x2000_0000, 256, 256 * 64, 16));
    try std.testing.expectEqual(@as(usize, 128), VcnContext.emitJpegIb(&ib_buf, 0x1000_0000, 1024, 0x2000_0000, 256, 256 * 64, 64));
    try std.testing.expectEqual(@as(usize, 80), VcnContext.emitJpegIb(&ib_buf, 0x1000_0000, 1024, 0x2000_0000, 256, 256 * 64, 15));
    try std.testing.expectEqual(@as(usize, 80), VcnContext.emitJpegIb(&ib_buf, 0x1000_0000, 1024, 0x2000_0000, 256, 256 * 64, 19));

    // Surface layout sizing
    const lay420 = try JpegSurfaceLayout.fromInfo(info1080, 12345);
    try std.testing.expectEqual(@as(usize, 2048), lay420.y_pitch);
    try std.testing.expectEqual(@as(usize, 2048 * 1088), lay420.uv_offset);
    try std.testing.expect(!lay420.is_gray);
    const lay_gray = try JpegSurfaceLayout.fromInfo(.{
        .width = 64,
        .height = 64,
        .num_components = 1,
        .is_baseline_yuv420 = false,
        .is_baseline_gray = true,
    }, 512);
    try std.testing.expect(lay_gray.is_gray);
    try std.testing.expectEqual(@as(usize, 0), lay_gray.uv_offset);
    try std.testing.expectEqual(@as(usize, 256 * 64), lay_gray.dst_bytes);

    // Oversized JPEG dimension guard
    try std.testing.expectError(error.UnsupportedJpeg, JpegSurfaceLayout.fromInfo(.{
        .width = 32768,
        .height = 32768,
        .num_components = 3,
        .is_baseline_yuv420 = true,
        .is_baseline_gray = false,
    }, 1024));

    // EXIF APP1 thumbnail inside MJPEG frame must not truncate at inner FF D9
    const fake_exif_jpeg = [_]u8{
        0xFF, 0xD8,
        0xFF, 0xE1,
        0x00, 0x0A,
        'E',  'x',
        0xFF, 0xD8,
        0x12, 0x34,
        0xFF, 0xD9,
        0xFF, 0xDA,
        0x00, 0x04,
        0x01, 0x02,
        0xAA, 0xFF,
        0x00, 0xFF,
        0xD0, 0xBB,
        0xFF, 0xD9,
    };
    const two_frames = try std.mem.concat(allocator, u8, &.{ &fake_exif_jpeg, &fake_exif_jpeg });
    defer allocator.free(two_frames);
    const split = try splitMjpegFrames(allocator, two_frames, 8);
    defer allocator.free(split);
    try std.testing.expectEqual(@as(usize, 2), split.len);
    try std.testing.expectEqual(fake_exif_jpeg.len, split[0].len);
    try std.testing.expectEqual(fake_exif_jpeg.len, split[1].len);
}
