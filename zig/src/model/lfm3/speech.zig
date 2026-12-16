//! LFM3 speech output: depthformer + codebook feedback embedding + LiquidCodec streaming decode.
const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const runner = @import("runner.zig");
const depth_mod = @import("depth.zig");
const codec_mod = @import("codec.zig");

pub const Frame = [depth_mod.num_codebooks]u16;
pub const hidden: u32 = 2048;
pub const audio_out_token_id: u32 = 125032;
pub const frame_samples = codec_mod.frame_samples;
const table_rows: usize = 24204;

pub const Speech = struct {
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    base: hal.GpuBuf,
    depth: depth_mod.Depth,
    codec: codec_mod.Codec,
    table: u64,
    k_sum: hal.KernelDesc,
    codes_va: u64,

    pub const weights_bytes: usize = depth_mod.Depth.weights_bytes + codec_mod.Codec.weights_bytes + 104 * 1024 * 1024;
    pub fn bytes() usize {
        return depth_mod.Depth.bytes() + codec_mod.Codec.bytes() + 64 * 1024;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        arena: *arena_mod.VramArena,
        pack: *const hix2pack.Hix2PackStream,
    ) !Speech {
        var s: Speech = undefined;
        s.device = device;
        s.q = q;
        s.base = arena.buf;
        s.depth = try depth_mod.Depth.init(allocator, io, device, q, sig, hsaco_dir, arena, pack);
        s.codec = try codec_mod.Codec.init(allocator, io, device, q, sig, hsaco_dir, arena, pack);
        s.table = (try runner.upload(allocator, device, arena, pack, "model.codebook_embedding.weight", table_rows * hidden)).va;
        const aud = try runner.loadModule(allocator, io, device, hsaco_dir, "lfm3_audio");
        s.k_sum = try device.getKernel(aud, "hix2_lfm3_codebook_sum_f16");
        s.codes_va = (try arena.alloc(64, 256)).va;
        return s;
    }

    /// `out_va[2048]` = sum_k codebook_embedding[codes[k] + 2017 k] (queued; caller syncs through the next forward).
    pub fn feedback(self: *Speech, codes: *const Frame, out_va: u64) !void {
        var c32: [depth_mod.num_codebooks]i32 = undefined;
        for (codes, &c32) |v, *o| o.* = v;
        try self.device.copyH2D(self.base, @intCast(self.codes_va - self.base.va), std.mem.sliceAsBytes(&c32));
        const a = abi.Hix2Lfm3CodebookSumArgs{ .table_va = self.table, .codes_va = self.codes_va, .out_va = out_va, .hidden = hidden, .n = depth_mod.num_codebooks, .vocab = depth_mod.vocab, .pad = 0 };
        try self.device.submitKernel(self.q, self.k_sum, .{ hidden / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a), null);
    }

    /// PCM (24 kHz mono, i16) newly final after `frames[0..n]` is known. `emitted` = samples already returned
    /// (global trimmed index). `last` flushes everything up to the end of the clip. Result is owned by the caller.
    pub fn pcmAfter(self: *Speech, allocator: std.mem.Allocator, frames: []const Frame, emitted: *usize, last: bool) ![]i16 {
        const n = frames.len;
        if (n == 0) return allocator.alloc(i16, 0);
        const s0: usize = if (n > codec_mod.context_frames + 1) n - 1 - codec_mod.context_frames else 0;
        const win = frames[s0..];
        const nf: u32 = @intCast(win.len);
        var codes: [codec_mod.max_frames * depth_mod.num_codebooks]i32 = undefined;
        for (0..nf) |f| for (0..depth_mod.num_codebooks) |k| {
            codes[k * nf + f] = win[f][k];
        };
        const spec_va = try self.codec.decodeSpectrum(allocator, codes[0 .. nf * depth_mod.num_codebooks], nf, null);
        const T: u32 = nf * codec_mod.tokens_per_frame;
        // global trimmed index g = 1920 * s0 + (u_local - 480); emit g in [emitted, end)
        const end_g: usize = if (last) frame_samples * n else frame_samples * n - 480;
        if (end_g <= emitted.*) return allocator.alloc(i16, 0);
        const u_lo: usize = emitted.* + 480 - frame_samples * s0; // local untrimmed start
        const tok_lo: u32 = @intCast(if (u_lo / codec_mod.hop >= 3) u_lo / codec_mod.hop - 3 else 0);
        const spec = try allocator.alloc(u16, @as(usize, T - tok_lo) * codec_mod.spec_dim);
        defer allocator.free(spec);
        try self.device.copyD2H(std.mem.sliceAsBytes(spec), self.base, @intCast(spec_va + @as(u64, tok_lo) * codec_mod.spec_dim * 2 - self.base.va));
        // istftRange expects the full-row index space: shift by tok_lo
        var first_u: usize = 0;
        const wav = try self.codec.istftRange(allocator, spec, T - tok_lo, 0, &first_u);
        defer allocator.free(wav);
        // wav index i <-> local untrimmed u = tok_lo*320 + first_u + i (first_u == 0 for tok_lo' == 0)
        const wav_u0: usize = @as(usize, tok_lo) * codec_mod.hop + first_u;
        const out = try allocator.alloc(i16, end_g - emitted.*);
        for (out, 0..) |*o, i| {
            const u = u_lo + i;
            const idx = u - wav_u0;
            const v = std.math.clamp(wav[idx], -1.0, 1.0);
            o.* = @intFromFloat(@round(v * 32767.0));
        }
        emitted.* = end_g;
        return out;
    }
};
