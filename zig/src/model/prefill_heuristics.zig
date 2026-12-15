//! Shared dynamic prefill heuristics (Split-KV sizing from hardware CU count and attention geometry).

const std = @import("std");
const hal = @import("../hal/hal.zig");

/// Returns the hardware CU count for `dev_idx` derived from `simdCount / 2`.
/// Falls back to 72 if the HAL reports 0.
pub fn cuCount(device: hal.DeviceHAL, dev_idx: u32) u32 {
    const simd_cnt = device.simdCount(dev_idx);
    return if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
}

/// Computes dynamic Split-KV split count from CU count, query-tile geometry, key span,
/// and optional Infinity Cache (L3) working-set stripe cap (`l3_stripe_bytes`).
/// Triggers Split-KV (`> 1`) whenever `ceil_div(m_tokens, br) * n_kv < cu_count * target_waves`
/// OR when `span_keys * kv_bytes_per_key > l3_stripe_bytes`, bounded by `work_splits` and `max_splits`.
pub fn computeAttnSplitsL3(
    cu_count: u32,
    m_tokens: u32,
    br: u32,
    n_kv: u32,
    span_keys: u32,
    block_size: u32,
    min_blocks_per_split: u32,
    max_splits: u32,
    target_waves: u32,
    kv_bytes_per_key: u64,
    l3_stripe_bytes: u64,
) u32 {
    if (m_tokens == 0 or max_splits <= 1) return 1;
    const eff_cu: u32 = if (cu_count > 0) cu_count else 72;
    const eff_br: u32 = @max(br, 1);
    const eff_n_kv: u32 = @max(n_kv, 1);
    const eff_blk: u32 = @max(block_size, 1);
    const eff_min_blks: u32 = @max(min_blocks_per_split, 1);
    const eff_waves: u32 = @max(target_waves, 1);

    const span_blocks: u32 = (span_keys + eff_blk - 1) / eff_blk;
    if (span_blocks < 2 * eff_min_blks) return 1;
    const work_splits: u32 = span_blocks / eff_min_blks;

    const q_tiles: u32 = (m_tokens + eff_br - 1) / eff_br;
    const base_ctas: u32 = @max(@as(u32, 1), q_tiles * eff_n_kv);
    const target_ctas: u32 = eff_cu * eff_waves;
    const cu_splits: u32 = if (base_ctas < target_ctas)
        (target_ctas + base_ctas - 1) / base_ctas
    else
        1;

    var l3_splits: u32 = 1;
    if (l3_stripe_bytes > 0 and kv_bytes_per_key > 0) {
        const kv_total_bytes: u64 = @as(u64, span_keys) * kv_bytes_per_key;
        if (kv_total_bytes > l3_stripe_bytes) {
            const raw_l3: u64 = (kv_total_bytes + l3_stripe_bytes - 1) / l3_stripe_bytes;
            l3_splits = @intCast(@min(@as(u64, max_splits), raw_l3));
        }
    }

    const want_splits: u32 = @max(cu_splits, l3_splits);
    if (want_splits <= 1) return 1;
    return @max(@as(u32, 1), @min(max_splits, @min(work_splits, want_splits)));
}

pub fn computeAttnSplitsWithTarget(
    cu_count: u32,
    m_tokens: u32,
    br: u32,
    n_kv: u32,
    span_keys: u32,
    block_size: u32,
    min_blocks_per_split: u32,
    max_splits: u32,
    target_waves: u32,
) u32 {
    return computeAttnSplitsL3(
        cu_count,
        m_tokens,
        br,
        n_kv,
        span_keys,
        block_size,
        min_blocks_per_split,
        max_splits,
        target_waves,
        0,
        0,
    );
}

/// Default dynamic Split-KV heuristic targeting 1 full CU wave of fat Q-tiled CTAs.
pub fn computeAttnSplits(
    cu_count: u32,
    m_tokens: u32,
    br: u32,
    n_kv: u32,
    span_keys: u32,
    block_size: u32,
    min_blocks_per_split: u32,
    max_splits: u32,
) u32 {
    return computeAttnSplitsWithTarget(
        cu_count,
        m_tokens,
        br,
        n_kv,
        span_keys,
        block_size,
        min_blocks_per_split,
        max_splits,
        1,
    );
}

/// Minimum sequence token count for chunkwise WY GDN recurrence and 2D conv+SiLU.
/// Below this threshold, serial VGPR-resident recurrence (`gdn_recurrence`) and
/// single-pass `gdn_conv_silu` avoid intermediate scratch traffic.
pub const gdn_chunk_min_tokens: u32 = 16;

/// Computes token chunk height `chunk_t` for 2D causal GDN conv+SiLU so the 2D grid
/// targets ~4 waves/CU across `(ceil(channels / 512), ceil(m_tokens / chunk_t))`.
pub fn computeGdnConvChunkT(cu_count: u32, channels: u32, m_tokens: u32) u32 {
    if (m_tokens <= 4) return @max(@as(u32, 1), m_tokens);
    const eff_cu: u32 = if (cu_count > 0) cu_count else 72;
    const grid_x: u32 = @max(@as(u32, 1), (channels + 511) / 512);
    const target_ctas: u32 = eff_cu * 4;
    const target_gy: u32 = @max(@as(u32, 1), (target_ctas + grid_x - 1) / grid_x);
    const raw_bt: u32 = (m_tokens + target_gy - 1) / target_gy;
    return std.math.clamp(raw_bt, 4, 32);
}

/// Selects chunkwise WY GDN prep+scan vs VGPR-resident `k_grp=8` serial recurrence.
/// With Wave 6 swizzled LDS + 4x8x8 parallel T-solve + FP16 shadow state, BT=32 WY
/// runs ~2.04x faster than `gdn_recurrence` at M=4096 (`1.076ms` vs `2.193ms`) with <1e-4 parity.
pub fn useGdnChunkWy(cu_count: u32, h_v: u32, m_tokens: u32) bool {
    return m_tokens >= 128 and chooseGdnChunkBt(cu_count, h_v, m_tokens) == 32;
}

/// Selects chunk tile `BT` (16 or 32) for chunkwise WY GDN prep/scan from CU count,
/// local value-head count, and token count. Uses `BT=32` once `h_v * ceil(m / 32) >= 2 * cu_count`.
pub fn chooseGdnChunkBt(cu_count: u32, h_v: u32, m_tokens: u32) u32 {
    const eff_cu: u32 = if (cu_count > 0) cu_count else 72;
    const ctas_32: u32 = h_v * ((m_tokens + 31) / 32);
    if (m_tokens >= 64 and ctas_32 >= eff_cu * 2) return 32;
    return 16;
}

test "computeAttnSplits scales with CU count and suppresses split when Q-tiles saturate CUs" {
    // Qwen4 V620 (72 CUs), BR=4, h_kv=2, block_size=16, min_blocks_per_split=4 (64 keys), max_splits=32
    // M=8 -> q_tiles=2, base_ctas=4 < 72, span=2048 (128 blocks): cu_splits=18, work_splits=32 -> 18
    try std.testing.expectEqual(@as(u32, 18), computeAttnSplits(72, 8, 4, 2, 2048, 16, 4, 32));
    // M=16 -> base_ctas=8 < 72 -> cu_splits=9 -> 9
    try std.testing.expectEqual(@as(u32, 9), computeAttnSplits(72, 16, 4, 2, 2048, 16, 4, 32));
    // M=32 -> base_ctas=16 < 72 -> cu_splits=5 -> 5
    try std.testing.expectEqual(@as(u32, 5), computeAttnSplits(72, 32, 4, 2, 2048, 16, 4, 32));
    // M=256 -> base_ctas=128 >= 72 -> 1 (no split)
    try std.testing.expectEqual(@as(u32, 1), computeAttnSplits(72, 256, 4, 2, 2048, 16, 4, 32));
    // TP=2 (h_kv=1) at M=256 -> base_ctas=64 < 72 -> splits=2
    try std.testing.expectEqual(@as(u32, 2), computeAttnSplits(72, 256, 4, 1, 2048, 16, 4, 32));
    // XTX (96 CUs) at M=128, h_kv=2 -> base_ctas=64 < 96 -> splits=2
    try std.testing.expectEqual(@as(u32, 2), computeAttnSplits(96, 128, 4, 2, 2048, 16, 4, 32));
    // Short span (< 2 * min_blocks_per_split) suppresses split
    try std.testing.expectEqual(@as(u32, 1), computeAttnSplits(72, 8, 4, 2, 96, 16, 4, 32));
    // Target 2 waves doubles target CTAs
    try std.testing.expectEqual(@as(u32, 18), computeAttnSplitsWithTarget(72, 16, 4, 2, 2048, 16, 4, 32, 2));
}

test "GDN chunkwise heuristics adapt cleanly across V620, XTX, and TP=2" {
    // V620 (72 CUs), channels=8192 (gx=16) -> target_gy=18
    try std.testing.expectEqual(@as(u32, 1), computeGdnConvChunkT(72, 8192, 1));
    try std.testing.expectEqual(@as(u32, 4), computeGdnConvChunkT(72, 8192, 32));
    try std.testing.expectEqual(@as(u32, 15), computeGdnConvChunkT(72, 8192, 256));
    try std.testing.expectEqual(@as(u32, 32), computeGdnConvChunkT(72, 8192, 1024));
    // XTX (96 CUs), channels=8192 (gx=16) -> target_gy=24 -> smaller chunk_t for more CTAs
    try std.testing.expectEqual(@as(u32, 11), computeGdnConvChunkT(96, 8192, 256));

    // Chunk BT selection: V620 (72 CUs), h_v=32 -> BT=16 at M=128 (128 CTAs < 144), BT=32 at M=256 (256 CTAs >= 144)
    try std.testing.expectEqual(@as(u32, 16), chooseGdnChunkBt(72, 32, 128));
    try std.testing.expectEqual(@as(u32, 32), chooseGdnChunkBt(72, 32, 256));
    // XTX (96 CUs), h_v=32 -> BT=16 at M=160 (160 CTAs < 192), BT=32 at M=192 (192 CTAs >= 192)
    try std.testing.expectEqual(@as(u32, 16), chooseGdnChunkBt(96, 32, 160));
    try std.testing.expectEqual(@as(u32, 32), chooseGdnChunkBt(96, 32, 192));
    // TP=2 (h_v=16) on V620 -> stays at BT=16 up to M=256 (128 CTAs < 144)
    try std.testing.expectEqual(@as(u32, 16), chooseGdnChunkBt(72, 16, 256));
    try std.testing.expectEqual(@as(u32, 32), chooseGdnChunkBt(72, 16, 288));
    // FlashNext TP=4 (h_v=12) on V620 -> BT=32 at M=4096
    try std.testing.expectEqual(@as(u32, 32), chooseGdnChunkBt(72, 12, 4096));
    try std.testing.expect(!useGdnChunkWy(72, 32, 128));
    try std.testing.expect(useGdnChunkWy(72, 32, 576));
    try std.testing.expect(useGdnChunkWy(72, 12, 4096));
}

test "computeAttnSplitsL3 enforces L3 stripe cap on saturated long-context prefill" {
    const l3_cap: u64 = 64 * 1024 * 1024;
    // M=4096 (base_ctas=1024 >> 72) at L=128K FP16 (4096 B/key total -> 512 MiB) -> 8 stripes
    try std.testing.expectEqual(@as(u32, 8), computeAttnSplitsL3(72, 4096, 8, 2, 131072, 16, 4, 32, 1, 4096, l3_cap));
    // M=4096 at L=128K INT8 (2176 B/key total -> 272 MiB) -> 5 stripes
    try std.testing.expectEqual(@as(u32, 5), computeAttnSplitsL3(72, 4096, 8, 2, 131072, 16, 4, 32, 1, 2176, l3_cap));
    // Short context L=2048 FP16 (8 MiB < 64 MiB) stays unsplit when saturated
    try std.testing.expectEqual(@as(u32, 1), computeAttnSplitsL3(72, 4096, 8, 2, 2048, 16, 4, 32, 1, 4096, l3_cap));
    // l3_stripe_bytes == 0 matches computeAttnSplitsWithTarget
    try std.testing.expectEqual(@as(u32, 1), computeAttnSplitsL3(72, 4096, 8, 2, 131072, 16, 4, 32, 1, 4096, 0));
}
