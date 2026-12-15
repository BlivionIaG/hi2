const std = @import("std");
const abi = @import("abi");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const KvOffloadMod = @import("../../mem/kv_offload.zig");
const qwen4_cfg = @import("config.zig");
const types = @import("types.zig");
pub const weights = @import("weights.zig");
const engine = @import("engine.zig");

pub const PleStorageMode = types.PleStorageMode;
pub const Qwen4EngineConfig = types.Qwen4EngineConfig;
pub const Qwen4Kernels = types.Qwen4Kernels;
pub const loadQwen4KernelsForDev = types.loadQwen4KernelsForDev;
pub const V5WeightHandle = types.V5WeightHandle;
pub const PleShardBacking = types.PleShardBacking;
pub const LayerPleWeights = types.LayerPleWeights;
pub const LayerGdnWeights = types.LayerGdnWeights;
pub const LayerQsaWeights = types.LayerQsaWeights;
pub const LayerAttentionWeights = types.LayerAttentionWeights;
pub const LayerHcWeights = types.LayerHcWeights;
pub const LayerMoeWeights = types.LayerMoeWeights;
pub const LayerWeights = types.LayerWeights;
pub const Qwen4ShardingPlan = types.Qwen4ShardingPlan;
pub const moeMaxCtas = types.moeMaxCtas;
pub const Qwen4VramEstimate = types.Qwen4VramEstimate;
pub const Qwen4SeqSlot = types.Qwen4SeqSlot;
pub const Qwen4Scratch = types.Qwen4Scratch;
pub const BatchSeqItem = types.BatchSeqItem;

pub const estimateServingVramFromPackTp = weights.estimateServingVramFromPackTp;
pub const Qwen4Weights = weights.Qwen4Weights;
pub const Qwen4PeerRank = weights.Qwen4PeerRank;
pub const VramQwen4PrefixSnapshot = weights.VramQwen4PrefixSnapshot;

pub const Qwen4Engine = engine.Qwen4Engine;
pub const qsa_kvstream = @import("qsa_kvstream.zig");

comptime {
    _ = qsa_kvstream;
}

test "Qwen4 QSA ABI struct sizes and int8_per32 KV sizing" {
    try std.testing.expectEqual(@as(usize, 152), @sizeOf(abi.Hix2Qwen4QsaPrepArgs));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(abi.Hix2Qwen4QsaIdxPrepArgs));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(abi.Hix2Qwen4QsaIdxTopkArgs));
    try std.testing.expectEqual(@as(usize, 112), @sizeOf(abi.Hix2Qwen4QsaAttnArgs));
    try std.testing.expectEqual(@as(usize, 120), @sizeOf(abi.Hix2Qwen4QsaAttnSplitArgs));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(abi.Hix2Qwen4QsaAttnReduceArgs));

    const default_cfg = Qwen4EngineConfig{};
    try std.testing.expectEqual(KvPagerMod.KvCacheMode.fp16, default_cfg.kv_mode);

    const fp16_blk = KvPagerMod.bytesPerBlock(.fp16, 2, 256, 16);
    const i8_blk = KvPagerMod.bytesPerBlock(.int8_per32, 2, 256, 16);
    try std.testing.expectEqual(@as(usize, 32 * 1024), fp16_blk);
    try std.testing.expectEqual(@as(usize, 18 * 1024), i8_blk);
    try std.testing.expectEqual(@as(usize, 180 * 1024), 10 * i8_blk);
    try std.testing.expectEqual(@as(usize, 45 * 4096), 10 * i8_blk);

    const mc = qwen4_cfg.defaultModelConfig();
    const fp16_slot = types.computePerSlotStateBytes(&mc, 40, 30, 10, 1024, .fp16);
    const i8_slot = types.computePerSlotStateBytes(&mc, 40, 30, 10, 1024, .int8_per32);
    try std.testing.expectEqual(10 * 64 * (fp16_blk - i8_blk), fp16_slot - i8_slot);

    var store = try KvOffloadMod.KvOffloadStore.init(std.testing.allocator, null, null, .{
        .block_bytes = i8_blk,
        .num_tracked_layers = 10,
        .num_ram_slots = 4,
    });
    defer store.deinit();
    try std.testing.expectEqual(@as(usize, 180 * 1024), store.slot_bytes);
}

test "Qwen4 QSA int8_per32 host quant-dequant cosine similarity >= 0.995" {
    const D: usize = 256;
    var src: [D]f32 = undefined;
    var rec: [D]i8 = undefined;
    var scales: [D / 32]f32 = undefined;
    var zeros: [D / 32]f32 = undefined;
    for (0..D) |i| {
        const x = @sin(@as(f32, @floatFromInt(i)) * 0.173) * 1.4 + @cos(@as(f32, @floatFromInt(i)) * 0.041) * 0.35;
        src[i] = @floatCast(@as(f16, @floatCast(x)));
    }
    for (0..D / 32) |g| {
        var lo: f32 = src[g * 32];
        var hi: f32 = src[g * 32];
        for (1..32) |j| {
            lo = @min(lo, src[g * 32 + j]);
            hi = @max(hi, src[g * 32 + j]);
        }
        const z_f16: f16 = @floatCast(0.5 * (lo + hi));
        const s_f16: f16 = @floatCast(@max((hi - lo) / 254.0, 1.0e-6));
        zeros[g] = @floatCast(z_f16);
        scales[g] = @floatCast(s_f16);
        for (0..32) |j| {
            const qf = @round((src[g * 32 + j] - zeros[g]) / scales[g]);
            rec[g * 32 + j] = @intFromFloat(std.math.clamp(qf, -127.0, 127.0));
        }
    }
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (0..D) |i| {
        const g = i / 32;
        const a: f64 = src[i];
        const b: f64 = @as(f64, @floatFromInt(rec[i])) * scales[g] + zeros[g];
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    const cos_sim = dot / (@sqrt(na) * @sqrt(nb));
    try std.testing.expect(cos_sim >= 0.995);
}

test "VramQwen4PrefixSnapshot save and restore descriptor directions" {
    const ple = [_]@import("../../mem/arena.zig").VramSlice{.{ .va = 0x1000, .offset = 0, .size = 256 }};
    const gdc = [_]@import("../../mem/arena.zig").VramSlice{.{ .va = 0x2000, .offset = 0, .size = 512 }};
    const gdr = [_]@import("../../mem/arena.zig").VramSlice{.{ .va = 0x3000, .offset = 0, .size = 1024 }};
    const qr = [_]@import("../../mem/arena.zig").VramSlice{.{ .va = 0x4000, .offset = 0, .size = 256 }};
    const qc = [_]@import("../../mem/arena.zig").VramSlice{.{ .va = 0x5000, .offset = 0, .size = 2048 }};
    const sl = Qwen4SeqSlot{
        .ple_conv_state = @constCast(&ple),
        .gdn_conv_state = @constCast(&gdc),
        .gdn_rec_state = @constCast(&gdr),
        .qsa_idx_k_ring = @constCast(&qr),
        .qsa_idx_k_comp = @constCast(&qc),
    };
    var descs: [5]abi.Hix2BatchCopyDesc = undefined;
    const n_save = VramQwen4PrefixSnapshot.buildSlotCopyDescs(&sl, 0xA0000, 512, true, &descs);
    try std.testing.expectEqual(@as(usize, 5), n_save);
    try std.testing.expectEqual(@as(u64, 0x1000), descs[0].src_va);
    try std.testing.expectEqual(@as(u64, 0xA0000), descs[0].dst_va);
    try std.testing.expectEqual(@as(u32, 512 / 4), descs[4].count_u32);

    const n_rest = VramQwen4PrefixSnapshot.buildSlotCopyDescs(&sl, 0xA0000, 512, false, &descs);
    try std.testing.expectEqual(@as(usize, 5), n_rest);
    try std.testing.expectEqual(@as(u64, 0xA0000), descs[0].src_va);
    try std.testing.expectEqual(@as(u64, 0x1000), descs[0].dst_va);
}
