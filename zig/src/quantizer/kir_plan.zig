// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Native Zig HIX2-KIR planning layer for the HI2 v6.2 batch Viterbi encoder.
//!
//! Pure and deterministic: no allocation, no clock, no randomness, no Python.
//! The planner mirrors the occupancy/LLC style of `src/gpu/arch_spec.zig`
//! (`planGemmSchedule`), reading wave size, CU, L2/L3 Infinity Cache, LDS, and
//! VGPR capabilities from `ArchSpec` to produce one encode plan per
//! `(cid, rows, cols)`:
//!   - codec family, `ks`/`nw`, fine-bit metadata (from `hi2_v6.CODES_V6`)
//!   - top-K beam width and candidate geometry
//!   - tiles per dispatch (one 16x16 tile per workgroup)
//!   - KIR HIP launch bounds (`__launch_bounds__(threads, min_waves_per_simd)`)
//!
//! `planGemmSchedule` itself is GEMM-specific (split-K, rasterization), so this
//! planner shares its ArchSpec occupancy and LLC math instead of calling it.
//!
//! Module gate (Zig module-root rules forbid `../gpu/arch_spec.zig` from a
//! plain `zig test src/quantizer/kir_plan.zig` invocation):
//!
//!   zig test --dep arch_spec --dep hi2_v6 \
//!     -Mroot=src/quantizer/kir_plan.zig \
//!     -March_spec=src/gpu/arch_spec.zig \
//!     -Mhi2_v6=src/loader/hi2_v6.zig

const std = @import("std");
const arch = @import("arch_spec");
const v6 = @import("hi2_v6");
pub const viterbi_codecs = @import("kir_viterbi_codecs.zig");

pub const ArchSpec = arch.ArchSpec;
pub const ArchId = arch.ArchId;
pub const ArchFamily = arch.ArchFamily;
pub const specFor = arch.specFor;

pub const TILE_H: u32 = v6.TILE_H_V6;
pub const TILE_W: u32 = v6.TILE_W_V6;
pub const TILE_ELEMS: u32 = v6.TILE_ELEMS_V6;

/// Each 4-weight Viterbi step spans one 32-bit trellis window; a 16x16 tile
/// has 256 weights, hence 64 steps.
pub const VITERBI_STEPS: u32 = TILE_ELEMS / 4;

/// CPU reference (`hi2_v62.MAX_BEAM`) and Metal KIR parity top-K beam width.
pub const reference_beam_width: u32 = 128;

/// Candidates retained per beam slot before the bitonic top-K pass
/// (matches `hi2_v62.MAX_CAND = 4 * MAX_BEAM` and Metal `CAND = 512`).
pub const candidates_per_beam: u32 = 4;

/// RDNA per-wave VGPR cap enforced by the ISA/register allocator.
pub const max_vgprs_per_wave: u32 = 256;

pub const PlanError = error{
    UnsupportedCodec,
    InvalidShape,
    InvalidArchSpec,
    VgprBudgetExceeded,
    LdsBudgetExceeded,
};

pub const CodecFamily = enum {
    u24_tri,
    u24_ih4s,
    u24_q2z,
    u24_p3sum,
    u24_p4sum,
    plain6,
    plain8,
    plain7,
};

pub fn codecFamilyFromV6(fam: u8) ?CodecFamily {
    return switch (fam) {
        v6.FAM_U24_TRI => .u24_tri,
        v6.FAM_U24_IH4S => .u24_ih4s,
        v6.FAM_U24_Q2Z => .u24_q2z,
        v6.FAM_U24_P3SUM => .u24_p3sum,
        v6.FAM_U24_P4SUM => .u24_p4sum,
        v6.FAM_PLAIN6 => .plain6,
        v6.FAM_PLAIN8 => .plain8,
        v6.FAM_PLAIN7 => .plain7,
        else => null,
    };
}

/// KIR HIP launch bounds and the resource occupancy behind them.
pub const LaunchBounds = struct {
    /// Arch wave size used to convert block threads into waves.
    wave_size: u32,
    /// First `__launch_bounds__` argument (workgroup size).
    threads_per_block: u32,
    /// Waves resident per workgroup (`threads_per_block / wave_size`).
    waves_per_block: u32,
    /// Second `__launch_bounds__` argument (occupancy floor in waves/SIMD).
    min_waves_per_simd: u32,
    /// Hardware max waves per SIMD from `ArchSpec`.
    max_waves_per_simd: u32,
    /// Analytical VGPR estimate before granule rounding.
    vgpr_estimate: u32,
    /// VGPRs per thread rounded up to `ArchSpec.vgpr_granule`.
    vgpr_alloc: u32,
    /// Granule-aligned VGPR cap compatible with `min_waves_per_simd`.
    max_vgprs: u32,
    /// Per-workgroup LDS footprint (16-byte aligned).
    lds_bytes: u32,
    /// VGPR-only waves per SIMD limit.
    vgpr_waves_per_simd: u32,
    /// LDS-only workgroups per CU limit.
    lds_blocks_per_cu: u32,
    /// Workgroups resident per CU from VGPR and LDS occupancy.
    blocks_per_cu: u32,
    /// Resident workgroups across all live CUs.
    max_concurrent_blocks: u32,

    /// Renders the `__launch_bounds__(threads, min_waves_per_simd)` attribute
    /// used by the KIR HIP Viterbi headers.
    pub fn formatHip(self: LaunchBounds, buf: []u8) ![]const u8 {
        return std.fmt.bufPrint(
            buf,
            "__launch_bounds__({d}, {d})",
            .{ self.threads_per_block, self.min_waves_per_simd },
        );
    }
};

/// Deterministic encode plan for one `(cid, rows, cols)` matrix shape.
pub const EncodePlan = struct {
    arch_id: ArchId,
    arch_family: ArchFamily,
    /// Live CU count used for occupancy and dispatch scaling.
    live_num_cus: u32,
    cid: u8,
    family: CodecFamily,
    v6_fam: u8,
    f_bits: u8,
    delta: u8,
    ks: u32,
    nw: u32,
    steps: u32,
    beam_width: u32,
    candidates: u32,
    candidates_per_thread: u32,
    rows: u32,
    cols: u32,
    tiles_per_row: u32,
    tiles_per_col: u32,
    total_tiles: u32,
    /// 16x16 tiles encoded by one kernel dispatch (`num_tiles` grid.x).
    tiles_per_dispatch: u32,
    num_dispatches: u32,
    /// f32 target + i8 q output + u32 packed words for one 16x16 tile.
    bytes_per_tile: u32,
    total_working_set_bytes: u64,
    dispatch_working_set_bytes: u64,
    fits_l2: bool,
    fits_l3: bool,
    /// Streaming L2 eviction hint for one-pass tile buffers when the whole
    /// problem exceeds the last-level cache.
    use_slc: bool,
    launch_bounds: LaunchBounds,

    pub fn hipLaunchBounds(self: EncodePlan, buf: []u8) ![]const u8 {
        return self.launch_bounds.formatHip(buf);
    }
};

fn ceilDivU32(n: u32, d: u32) u32 {
    std.debug.assert(d != 0);
    const n64: u64 = n;
    const d64: u64 = d;
    return @intCast(@max(@as(u64, 1), (n64 + d64 - 1) / d64));
}

/// Batch support is defined by the shared `kir_viterbi_codecs.inc` descriptor
/// table: every codec used by the v6.2 fast/quality ladders (plus the legacy
/// batch-supported cids 2, 8, 12). Unsupported cids are rejected explicitly.
fn batchCodecSupported(cid: u8, code: v6.V6CodeSpec) bool {
    const desc = viterbi_codecs.find(cid) orelse return false;
    return desc.fam == code.fam and
        desc.ks == code.ks_c and
        desc.f_bits == code.f_bits and
        desc.delta == code.delta and
        desc.n_words == code.n_words;
}

fn resolveCodec(cid: u8) PlanError!v6.V6CodeSpec {
    const code = v6.codeSpec(cid) catch return error.UnsupportedCodec;
    if (!batchCodecSupported(cid, code)) return error.UnsupportedCodec;
    if (code.fam == v6.FAM_PLAIN8) {
        if (code.n_words != 64) return error.UnsupportedCodec;
        return code;
    }
    // The generic KIR kernels support KS 6..12 in a 24-bit trellis window.
    if (code.ks_c < 6 or code.ks_c > 12) return error.UnsupportedCodec;
    if (code.n_words == 0) return error.UnsupportedCodec;
    return code;
}

/// LDS footprint of one Viterbi workgroup, matching the KIR HIP/Metal stage
/// buffers: s_y, s_e0, s_c, s_sm, s_bt (for KS <= 9) or s_prev + s_br,
/// s_edge, s_win, optional s_fw, and s_s0.
fn estimateLdsBytes(code: v6.V6CodeSpec, beam_width: u32, candidates: u32) u32 {
    if (code.fam == v6.FAM_PLAIN8) return 0;
    var bytes: u64 = 0;
    bytes += @as(u64, TILE_ELEMS) * @sizeOf(f32); // s_y[256]
    bytes += 256 * @sizeOf(f32); // s_e0[256]
    bytes += @as(u64, candidates) * @sizeOf(u32); // s_c[CAND]
    bytes += @as(u64, candidates) * @sizeOf(u32); // s_sm[CAND]
    if (code.ks_c <= 9) {
        bytes += @as(u64, VITERBI_STEPS) * beam_width * @sizeOf(u16); // s_bt[64*BEAM]
    } else {
        bytes += @as(u64, VITERBI_STEPS) * beam_width * @sizeOf(u8); // s_prev[64*BEAM]
        bytes += @as(u64, VITERBI_STEPS) * beam_width * @sizeOf(u16); // s_br[64*BEAM]
    }
    bytes += 16 * @sizeOf(u32); // s_edge[16]
    bytes += @as(u64, VITERBI_STEPS) * @sizeOf(u16); // s_win[64]
    bytes += @as(u64, if (code.f_bits > 0) VITERBI_STEPS else 1) * @sizeOf(u32); // s_fw
    bytes += @sizeOf(u32); // s_s0
    bytes = ((bytes + 15) / 16) * 16;
    return @intCast(bytes);
}

/// Analytical register pressure for the scalar 64-step top-128 beam kernel.
/// Components mirror the kernel stages: control/addresses, live candidates,
/// step evaluation, family math, fine-bit lanes, branch decoding, bitonic
/// sort, and extra per-thread candidate slots.
fn estimateVgprs(
    code: v6.V6CodeSpec,
    family: CodecFamily,
    candidates: u32,
    threads_per_block: u32,
) u32 {
    const control: u32 = 24;
    const candidate_state: u32 = 12;
    const eval_work: u32 = 12;
    const family_extra: u32 = switch (family) {
        .u24_tri => 4,
        .u24_ih4s, .u24_p3sum => 8,
        else => 0,
    };
    const f_bits: u32 = @as(u32, code.f_bits);
    const fine_extra: u32 = if (f_bits == 0) 0 else 2 + 2 * f_bits;
    const ks_extra: u32 = 2 * ceilDivU32(@as(u32, code.ks_c), 4);
    const sort_extra: u32 = 8;
    const per_thread = ceilDivU32(candidates, threads_per_block);
    const multi_candidate_extra: u32 = (per_thread - 1) * 4;
    return control + candidate_state + eval_work + family_extra + fine_extra +
        ks_extra + sort_extra + multi_candidate_extra;
}

/// Plans the encoder for `spec` using `spec.default_cus` as the CU count.
/// Deterministic for a given `(spec, cid, rows, cols)`.
pub fn planEncode(
    spec: ArchSpec,
    cid: u8,
    rows: u32,
    cols: u32,
) PlanError!EncodePlan {
    return planEncodeLive(spec, spec.default_cus, cid, rows, cols);
}

/// Same as `planEncode`, scaled to `live_num_cus` (clamped to at least 1,
/// matching `arch_spec.planGemmSchedule`).
pub fn planEncodeLive(
    spec: ArchSpec,
    live_num_cus: u32,
    cid: u8,
    rows: u32,
    cols: u32,
) PlanError!EncodePlan {
    if (spec.wave_size == 0 or spec.simds_per_cu == 0 or
        spec.vgprs_per_simd == 0 or spec.vgpr_granule == 0 or
        spec.max_waves_per_simd == 0 or spec.lds_per_cu_bytes == 0)
    {
        return error.InvalidArchSpec;
    }
    if (rows == 0 or cols == 0 or rows % TILE_H != 0 or cols % TILE_W != 0) {
        return error.InvalidShape;
    }

    const code = try resolveCodec(cid);
    const family = codecFamilyFromV6(code.fam) orelse return error.UnsupportedCodec;

    const tiles_per_row = rows / TILE_H;
    const tiles_per_col = cols / TILE_W;
    const total_tiles_u64 = @as(u64, tiles_per_row) * @as(u64, tiles_per_col);
    if (total_tiles_u64 == 0 or total_tiles_u64 > std.math.maxInt(u32)) {
        return error.InvalidShape;
    }
    const total_tiles: u32 = @intCast(total_tiles_u64);

    const beam_width: u32 = reference_beam_width;
    const candidates: u32 = beam_width * candidates_per_beam;

    // One workgroup per 16x16 tile; one thread per target element load.
    const waves_per_block = ceilDivU32(TILE_ELEMS, spec.wave_size);
    const threads_per_block = waves_per_block * spec.wave_size;
    const candidates_per_thread = ceilDivU32(candidates, threads_per_block);

    const lds_bytes = estimateLdsBytes(code, beam_width, candidates);
    if (lds_bytes > spec.lds_per_cu_bytes) return error.LdsBudgetExceeded;

    const vgpr_estimate = estimateVgprs(code, family, candidates, threads_per_block);
    const gran = spec.vgpr_granule;
    const vgpr_alloc = @max(gran, ((vgpr_estimate + gran - 1) / gran) * gran);
    if (vgpr_alloc > max_vgprs_per_wave or vgpr_alloc > spec.vgprs_per_simd) {
        return error.VgprBudgetExceeded;
    }
    const vgpr_waves_per_simd = @max(
        @as(u32, 1),
        @min(spec.max_waves_per_simd, spec.vgprs_per_simd / vgpr_alloc),
    );

    const waves_per_cu_by_vgpr = @max(@as(u32, 1), vgpr_waves_per_simd * spec.simds_per_cu);
    const blocks_by_waves = @max(@as(u32, 1), waves_per_cu_by_vgpr / waves_per_block);
    const lds_blocks_per_cu = if (lds_bytes == 0)
        blocks_by_waves
    else
        @max(@as(u32, 1), spec.lds_per_cu_bytes / lds_bytes);
    const blocks_per_cu = @max(@as(u32, 1), @min(blocks_by_waves, lds_blocks_per_cu));

    const waves_from_blocks = @max(
        @as(u32, 1),
        (blocks_per_cu * waves_per_block) / spec.simds_per_cu,
    );
    const waves_per_simd = @max(
        @as(u32, 1),
        @min(@min(spec.max_waves_per_simd, vgpr_waves_per_simd), waves_from_blocks),
    );

    const raw_vgpr_cap = @min(max_vgprs_per_wave, spec.vgprs_per_simd / waves_per_simd);
    const aligned_vgpr_cap = (raw_vgpr_cap / gran) * gran;
    const max_vgprs = @max(vgpr_alloc, @min(max_vgprs_per_wave, @max(gran, aligned_vgpr_cap)));

    const live_cus = @max(@as(u32, 1), live_num_cus);
    const max_concurrent_blocks: u32 = @intCast(@min(
        @as(u64, live_cus) * blocks_per_cu,
        std.math.maxInt(u32),
    ));

    const bytes_per_tile: u32 = TILE_ELEMS *
        (@as(u32, @sizeOf(f32)) + @as(u32, @sizeOf(i8))) +
        @as(u32, code.n_words) * @as(u32, @sizeOf(u32));
    const total_working_set_bytes = @as(u64, total_tiles) * bytes_per_tile;

    const l2_bytes = spec.l2Bytes();
    const l3_bytes = spec.l3Bytes();
    const llc_bytes = if (l3_bytes > 0) l3_bytes else l2_bytes;
    const fits_l2 = total_working_set_bytes <= l2_bytes;
    const fits_l3 = if (l3_bytes > 0) total_working_set_bytes <= l3_bytes else fits_l2;
    const use_slc = !fits_l3;

    // Keep one dispatch resident in the LLC. When the whole problem fits,
    // dispatch it once; otherwise quantize the LLC tile budget down to a whole
    // wave of resident workgroups so non-final dispatches stay balanced.
    const llc_tiles_cap_u64 = @max(@as(u64, 1), llc_bytes / bytes_per_tile);
    const llc_tiles_cap: u32 = @intCast(@min(
        llc_tiles_cap_u64,
        @as(u64, std.math.maxInt(u32)),
    ));
    const fill_tiles = max_concurrent_blocks;
    var tiles_per_dispatch: u32 = total_tiles;
    if (total_tiles > llc_tiles_cap) {
        if (llc_tiles_cap <= fill_tiles) {
            tiles_per_dispatch = @min(total_tiles, fill_tiles);
        } else {
            const waves = llc_tiles_cap / fill_tiles;
            const chunk = @as(u64, waves) * fill_tiles;
            tiles_per_dispatch = @intCast(@min(@as(u64, total_tiles), chunk));
        }
    }
    const num_dispatches = ceilDivU32(total_tiles, tiles_per_dispatch);
    const dispatch_working_set_bytes = @as(u64, tiles_per_dispatch) * bytes_per_tile;

    return .{
        .arch_id = spec.id,
        .arch_family = spec.family,
        .live_num_cus = live_cus,
        .cid = cid,
        .family = family,
        .v6_fam = code.fam,
        .f_bits = code.f_bits,
        .delta = code.delta,
        .ks = @intCast(code.ks_c),
        .nw = @intCast(code.n_words),
        .steps = VITERBI_STEPS,
        .beam_width = beam_width,
        .candidates = candidates,
        .candidates_per_thread = candidates_per_thread,
        .rows = rows,
        .cols = cols,
        .tiles_per_row = tiles_per_row,
        .tiles_per_col = tiles_per_col,
        .total_tiles = total_tiles,
        .tiles_per_dispatch = tiles_per_dispatch,
        .num_dispatches = num_dispatches,
        .bytes_per_tile = bytes_per_tile,
        .total_working_set_bytes = total_working_set_bytes,
        .dispatch_working_set_bytes = dispatch_working_set_bytes,
        .fits_l2 = fits_l2,
        .fits_l3 = fits_l3,
        .use_slc = use_slc,
        .launch_bounds = .{
            .wave_size = spec.wave_size,
            .threads_per_block = threads_per_block,
            .waves_per_block = waves_per_block,
            .min_waves_per_simd = waves_per_simd,
            .max_waves_per_simd = spec.max_waves_per_simd,
            .vgpr_estimate = vgpr_estimate,
            .vgpr_alloc = vgpr_alloc,
            .max_vgprs = max_vgprs,
            .lds_bytes = lds_bytes,
            .vgpr_waves_per_simd = vgpr_waves_per_simd,
            .lds_blocks_per_cu = lds_blocks_per_cu,
            .blocks_per_cu = blocks_per_cu,
            .max_concurrent_blocks = max_concurrent_blocks,
        },
    };
}

test "gfx1030 and gfx1100 arch specs drive launch bounds and occupancy" {
    const v620 = arch.specFor(.gfx1030);
    const xtx = arch.specFor(.gfx1100);
    const p1030 = try planEncode(v620, 2, 1024, 896);
    const p1100 = try planEncode(xtx, 2, 1024, 896);

    try std.testing.expectEqual(ArchId.gfx1030, p1030.arch_id);
    try std.testing.expectEqual(ArchId.gfx1100, p1100.arch_id);
    try std.testing.expectEqual(ArchFamily.rdna2, p1030.arch_family);
    try std.testing.expectEqual(ArchFamily.rdna3, p1100.arch_family);
    try std.testing.expectEqual(v620.default_cus, p1030.live_num_cus);
    try std.testing.expectEqual(xtx.default_cus, p1100.live_num_cus);

    // Wave geometry comes from the arch wave size and the 16x16 tile.
    try std.testing.expectEqual(@as(u32, 256), p1030.launch_bounds.threads_per_block);
    try std.testing.expectEqual(@as(u32, 256), p1100.launch_bounds.threads_per_block);
    try std.testing.expectEqual(
        p1030.launch_bounds.threads_per_block / v620.wave_size,
        p1030.launch_bounds.waves_per_block,
    );
    try std.testing.expectEqual(
        p1100.launch_bounds.threads_per_block / xtx.wave_size,
        p1100.launch_bounds.waves_per_block,
    );
    try std.testing.expectEqual(v620.wave_size, p1030.launch_bounds.wave_size);
    try std.testing.expectEqual(xtx.wave_size, p1100.launch_bounds.wave_size);
    try std.testing.expectEqual(v620.max_waves_per_simd, p1030.launch_bounds.max_waves_per_simd);
    try std.testing.expectEqual(xtx.max_waves_per_simd, p1100.launch_bounds.max_waves_per_simd);

    // VGPR and LDS budgets are respected; the larger RDNA3 VGPR file raises
    // the per-wave cap at the same planned occupancy.
    try std.testing.expect(p1030.launch_bounds.vgpr_alloc % v620.vgpr_granule == 0);
    try std.testing.expect(p1100.launch_bounds.vgpr_alloc % xtx.vgpr_granule == 0);
    try std.testing.expect(p1030.launch_bounds.max_vgprs >= p1030.launch_bounds.vgpr_alloc);
    try std.testing.expect(p1100.launch_bounds.max_vgprs >= p1100.launch_bounds.vgpr_alloc);
    try std.testing.expect(p1030.launch_bounds.max_vgprs <= max_vgprs_per_wave);
    try std.testing.expect(p1100.launch_bounds.max_vgprs <= max_vgprs_per_wave);
    try std.testing.expect(p1030.launch_bounds.lds_bytes <= v620.lds_per_cu_bytes);
    try std.testing.expect(p1100.launch_bounds.lds_bytes <= xtx.lds_per_cu_bytes);
    try std.testing.expect(p1030.launch_bounds.blocks_per_cu <= p1030.launch_bounds.lds_blocks_per_cu);
    try std.testing.expect(p1100.launch_bounds.blocks_per_cu <= p1100.launch_bounds.lds_blocks_per_cu);
    try std.testing.expectEqual(
        v620.default_cus * p1030.launch_bounds.blocks_per_cu,
        p1030.launch_bounds.max_concurrent_blocks,
    );
    try std.testing.expectEqual(
        xtx.default_cus * p1100.launch_bounds.blocks_per_cu,
        p1100.launch_bounds.max_concurrent_blocks,
    );

    try std.testing.expect(p1030.launch_bounds.min_waves_per_simd == p1100.launch_bounds.min_waves_per_simd);
    try std.testing.expect(p1030.launch_bounds.max_vgprs < p1100.launch_bounds.max_vgprs);
    try std.testing.expect(p1030.launch_bounds.max_concurrent_blocks < p1100.launch_bounds.max_concurrent_blocks);

    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("__launch_bounds__(256, 8)", try p1030.hipLaunchBounds(&buf));
    try std.testing.expectEqualStrings("__launch_bounds__(256, 8)", try p1100.hipLaunchBounds(&buf));
}

test "gfx1030 and gfx1100 L2 and L3 capacities alter cache fit and dispatches" {
    const v620 = arch.specFor(.gfx1030);
    const xtx = arch.specFor(.gfx1100);

    // 4.64 MiB working set: exceeds V620 4 MiB L2, fits RX 7900 6 MiB L2.
    const l2_1030 = try planEncode(v620, 2, 1024, 896);
    const l2_1100 = try planEncode(xtx, 2, 1024, 896);
    try std.testing.expect(l2_1030.total_working_set_bytes > v620.l2Bytes());
    try std.testing.expect(l2_1030.total_working_set_bytes <= xtx.l2Bytes());
    try std.testing.expect(!l2_1030.fits_l2);
    try std.testing.expect(l2_1100.fits_l2);
    try std.testing.expect(l2_1030.fits_l3);
    try std.testing.expect(l2_1100.fits_l3);
    try std.testing.expect(!l2_1030.use_slc);
    try std.testing.expect(!l2_1100.use_slc);
    try std.testing.expectEqual(@as(u32, 1), l2_1030.num_dispatches);
    try std.testing.expectEqual(@as(u32, 1), l2_1100.num_dispatches);
    try std.testing.expectEqual(l2_1030.total_tiles, l2_1030.tiles_per_dispatch);
    try std.testing.expectEqual(l2_1100.total_tiles, l2_1100.tiles_per_dispatch);

    // ~101 MiB working set: fits V620 128 MiB Infinity Cache, exceeds RX 7900 96 MiB.
    const l3_1030 = try planEncode(v620, 2, 4096, 4864);
    const l3_1100 = try planEncode(xtx, 2, 4096, 4864);
    try std.testing.expect(l3_1030.total_working_set_bytes <= v620.l3Bytes());
    try std.testing.expect(l3_1100.total_working_set_bytes > xtx.l3Bytes());
    try std.testing.expect(l3_1030.fits_l3);
    try std.testing.expect(!l3_1100.fits_l3);
    try std.testing.expect(!l3_1030.use_slc);
    try std.testing.expect(l3_1100.use_slc);
    try std.testing.expectEqual(l3_1030.total_tiles, l3_1030.tiles_per_dispatch);
    try std.testing.expectEqual(@as(u32, 1), l3_1030.num_dispatches);
    try std.testing.expect(l3_1100.tiles_per_dispatch < l3_1100.total_tiles);
    try std.testing.expect(l3_1100.num_dispatches > 1);
    try std.testing.expectEqual(
        @as(u32, 0),
        l3_1100.tiles_per_dispatch % l3_1100.launch_bounds.max_concurrent_blocks,
    );
    try std.testing.expect(l3_1100.dispatch_working_set_bytes <= xtx.l3Bytes());
    try std.testing.expect(
        @as(u64, l3_1100.tiles_per_dispatch) * (l3_1100.num_dispatches - 1) <
            l3_1100.total_tiles,
    );
}

test "deterministic encode plans for cids 2/5/8/11/12/15" {
    const v620 = arch.specFor(.gfx1030);
    const xtx = arch.specFor(.gfx1100);
    const Expected = struct {
        cid: u8,
        family: CodecFamily,
        ks: u32,
        nw: u32,
        f_bits: u8,
    };
    const expected = [_]Expected{
        .{ .cid = 2, .family = .u24_tri, .ks = 10, .nw = 20, .f_bits = 0 },
        .{ .cid = 5, .family = .u24_tri, .ks = 7, .nw = 22, .f_bits = 1 },
        .{ .cid = 8, .family = .u24_tri, .ks = 12, .nw = 24, .f_bits = 0 },
        .{ .cid = 11, .family = .u24_ih4s, .ks = 6, .nw = 28, .f_bits = 2 },
        .{ .cid = 12, .family = .u24_ih4s, .ks = 6, .nw = 28, .f_bits = 2 },
        .{ .cid = 15, .family = .u24_p3sum, .ks = 7, .nw = 22, .f_bits = 1 },
    };
    const rows: u32 = 256;
    const cols: u32 = 1024;

    for ([_]ArchSpec{ v620, xtx }) |spec| {
        for (expected) |e| {
            const a = try planEncode(spec, e.cid, rows, cols);
            const b = try planEncode(spec, e.cid, rows, cols);
            try std.testing.expect(std.meta.eql(a, b));

            const code = try v6.codeSpec(e.cid);
            try std.testing.expectEqual(e.cid, a.cid);
            try std.testing.expectEqual(e.family, a.family);
            try std.testing.expectEqual(e.ks, a.ks);
            try std.testing.expectEqual(e.nw, a.nw);
            try std.testing.expectEqual(e.f_bits, a.f_bits);
            try std.testing.expectEqual(code.fam, a.v6_fam);
            try std.testing.expectEqual(code.delta, a.delta);
            try std.testing.expectEqual(@as(u32, code.ks_c), a.ks);
            try std.testing.expectEqual(@as(u32, code.n_words), a.nw);
            try std.testing.expectEqual(code.f_bits, a.f_bits);

            try std.testing.expectEqual(reference_beam_width, a.beam_width);
            try std.testing.expectEqual(@as(u32, 128), a.beam_width);
            try std.testing.expectEqual(@as(u32, 512), a.candidates);
            try std.testing.expectEqual(@as(u32, 64), a.steps);
            try std.testing.expectEqual(@as(u32, 2), a.candidates_per_thread);
            try std.testing.expectEqual(rows / TILE_H, a.tiles_per_row);
            try std.testing.expectEqual(cols / TILE_W, a.tiles_per_col);
            try std.testing.expectEqual(a.tiles_per_row * a.tiles_per_col, a.total_tiles);
            try std.testing.expectEqual(a.total_tiles, a.tiles_per_dispatch);
            try std.testing.expectEqual(@as(u32, 1), a.num_dispatches);
            try std.testing.expectEqual(@as(u32, 256), a.launch_bounds.threads_per_block);
            try std.testing.expect(a.launch_bounds.min_waves_per_simd >= 1);
            try std.testing.expect(a.launch_bounds.min_waves_per_simd <= spec.max_waves_per_simd);
            try std.testing.expect(a.launch_bounds.max_vgprs >= a.launch_bounds.vgpr_alloc);
            try std.testing.expect(a.launch_bounds.lds_bytes <= spec.lds_per_cu_bytes);
            try std.testing.expectEqual(
                spec.default_cus * a.launch_bounds.blocks_per_cu,
                a.launch_bounds.max_concurrent_blocks,
            );
        }
    }
}

test "live CU count scales resident blocks and dispatch chunks" {
    const v620 = arch.specFor(.gfx1030);
    const rows: u32 = 4096;
    const cols: u32 = 16384;

    const one = try planEncodeLive(v620, 1, 2, rows, cols);
    const half = try planEncodeLive(v620, v620.default_cus / 2, 2, rows, cols);
    const full = try planEncode(v620, 2, rows, cols);
    const explicit = try planEncodeLive(v620, v620.default_cus, 2, rows, cols);

    try std.testing.expect(std.meta.eql(full, explicit));
    try std.testing.expectEqual(@as(u32, 1), one.live_num_cus);
    try std.testing.expectEqual(one.launch_bounds.blocks_per_cu, one.launch_bounds.max_concurrent_blocks);
    try std.testing.expectEqual(
        half.live_num_cus * half.launch_bounds.blocks_per_cu,
        half.launch_bounds.max_concurrent_blocks,
    );
    try std.testing.expectEqual(v620.default_cus, full.live_num_cus);
    try std.testing.expectEqual(
        v620.default_cus * full.launch_bounds.blocks_per_cu,
        full.launch_bounds.max_concurrent_blocks,
    );
    try std.testing.expect(one.launch_bounds.max_concurrent_blocks < full.launch_bounds.max_concurrent_blocks);
    try std.testing.expect(
        one.launch_bounds.max_concurrent_blocks < half.launch_bounds.max_concurrent_blocks,
    );

    try std.testing.expectEqual(full.total_tiles, one.total_tiles);
    try std.testing.expect(full.total_working_set_bytes > v620.l3Bytes());
    try std.testing.expect(full.tiles_per_dispatch < full.total_tiles);
    try std.testing.expectEqual(
        @as(u32, 0),
        full.tiles_per_dispatch % full.launch_bounds.max_concurrent_blocks,
    );
    try std.testing.expectEqual(
        @as(u32, 0),
        one.tiles_per_dispatch % one.launch_bounds.max_concurrent_blocks,
    );
    try std.testing.expect(one.tiles_per_dispatch != full.tiles_per_dispatch);
}

test "shared descriptor table covers every v6.2 ladder codec" {
    const v620 = arch.specFor(.gfx1030);
    const optimized_ladder = [_]u8{
        0,  1,  2,  4,  5,  6,  8,  9,  10, 11, 12, 14, 15,
        17, 18, 19, 20, 23, 24, 25, 27, 28, 29, 33, 34, 35,
        36, 37, 38,
    };
    for ([_][]const u8{&optimized_ladder}) |ladder| {
        for (ladder) |cid| {
            try std.testing.expect(viterbi_codecs.find(cid) != null);
            const code = try v6.codeSpec(cid);
            const plan = try planEncode(v620, cid, 16, 128);
            try std.testing.expectEqual(@as(u32, 8), plan.total_tiles);
            try std.testing.expectEqual(@as(u32, code.ks_c), plan.ks);
            try std.testing.expectEqual(@as(u32, code.n_words), plan.nw);
            try std.testing.expectEqual(code.f_bits, plan.f_bits);
            try std.testing.expectEqual(code.delta, plan.delta);
            try std.testing.expectEqual(code.fam, plan.v6_fam);
        }
    }
    for (viterbi_codecs.descriptors) |desc| {
        const code = try v6.codeSpec(desc.cid);
        try std.testing.expectEqual(code.fam, desc.fam);
        try std.testing.expectEqual(code.ks_c, desc.ks);
        try std.testing.expectEqual(code.f_bits, desc.f_bits);
        try std.testing.expectEqual(code.delta, desc.delta);
        try std.testing.expectEqual(code.n_words, desc.n_words);
    }
}
test "unsupported codecs, bad shapes, and tight hardware budgets are rejected" {
    const v620 = arch.specFor(.gfx1030);

    try std.testing.expectError(error.UnsupportedCodec, planEncode(v620, 22, 64, 128));
    try std.testing.expectError(error.UnsupportedCodec, planEncode(v620, 7, 64, 128));
    try std.testing.expectError(error.UnsupportedCodec, planEncode(v620, 255, 64, 128));

    try std.testing.expectError(error.InvalidShape, planEncode(v620, 2, 0, 128));
    try std.testing.expectError(error.InvalidShape, planEncode(v620, 2, 15, 128));
    try std.testing.expectError(error.InvalidShape, planEncode(v620, 2, 16, 24));
    try std.testing.expectError(error.InvalidShape, planEncode(v620, 2, 0xFFFF_FFF0, 0xFFFF_FFF0));

    const min = try planEncode(v620, 2, 16, 16);
    try std.testing.expectEqual(@as(u32, 1), min.total_tiles);
    try std.testing.expectEqual(@as(u32, 1), min.tiles_per_dispatch);
    try std.testing.expectEqual(@as(u32, 1), min.num_dispatches);

    var bad_arch = v620;
    bad_arch.wave_size = 0;
    try std.testing.expectError(error.InvalidArchSpec, planEncode(bad_arch, 2, 64, 128));

    var tight_lds = v620;
    tight_lds.lds_per_cu_bytes = 1024;
    try std.testing.expectError(error.LdsBudgetExceeded, planEncode(tight_lds, 2, 64, 128));

    var tight_vgpr = v620;
    tight_vgpr.vgprs_per_simd = 16;
    try std.testing.expectError(error.VgprBudgetExceeded, planEncode(tight_vgpr, 2, 64, 128));
}
