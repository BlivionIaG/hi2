// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Native Zig HIX2-KIR compute layer for quantizer preprocessing primitives.
//!
//! Pure and deterministic mirror of `kernels/hip/quant/hix2_quant_compute.h`:
//!   - 128-wide normalized FWHT with HI2 column signs (`rot1d` / `unrot1d`)
//!   - per-row weight scale derivation (`rms / sigma_c`, zero-row safe)
//!   - per-token symmetric int8 activation quantize/dequantize
//!
//! No allocation, no clock, no randomness, no Python. The transform keeps
//! f64 intermediates before rounding to f32 so the encoder's existing
//! FWHT-128 rotation precision is preserved.

const std = @import("std");

pub const TILE_ELEMS: usize = 128;
pub const HASH_MUL: u32 = 2654435761;
pub const SEED_COL: u32 = 0x12345678;
pub const SEED_ROW: u32 = 0x9E3779B9;
pub const INV_SQRT128: f32 = 0.08838834764831845;
pub const I8_MAX: f32 = 127.0;

/// HI2 column sign-flip PRNG (`(seed ^ idx) * HASH_MUL` high bit).
pub fn colSign(seed: u32, idx: u32) f32 {
    const h = (seed ^ idx) *% HASH_MUL;
    return if ((h >> 31) != 0) -1.0 else 1.0;
}

fn fwht128F64Inplace(s: *[TILE_ELEMS]f64) void {
    var n: usize = 1;
    while (n < TILE_ELEMS) : (n *= 2) {
        var i: usize = 0;
        while (i < TILE_ELEMS) : (i += 2 * n) {
            for (0..n) |j| {
                const a = s[i + j];
                const b = s[i + n + j];
                s[i + j] = a + b;
                s[i + n + j] = a - b;
            }
        }
    }
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(TILE_ELEMS)));
    for (s) |*v| v.* *= scale;
}

/// 128-wide normalized FWHT in place (`1/sqrt(128)` scaling).
pub fn fwht128Inplace(vec: *[TILE_ELEMS]f32) void {
    var tmp: [TILE_ELEMS]f64 = undefined;
    for (vec, 0..) |v, i| tmp[i] = @floatCast(v);
    fwht128F64Inplace(&tmp);
    for (vec, 0..) |*v, i| v.* = @floatCast(tmp[i]);
}

/// Forward HI2 input rotation: column signs, then normalized FWHT-128.
pub fn rotate128(
    src: *const [TILE_ELEMS]f32,
    dst: *[TILE_ELEMS]f32,
    col_off: u32,
    seed: u32,
) void {
    var tmp: [TILE_ELEMS]f64 = undefined;
    for (src, 0..) |v, i| {
        const sign: f64 = colSign(seed, col_off +% @as(u32, @intCast(i)));
        tmp[i] = @as(f64, v) * sign;
    }
    fwht128F64Inplace(&tmp);
    for (tmp, 0..) |v, i| dst[i] = @floatCast(v);
}

/// Inverse of `rotate128`: normalized FWHT-128, then column signs.
pub fn unrotate128(
    src: *const [TILE_ELEMS]f32,
    dst: *[TILE_ELEMS]f32,
    col_off: u32,
    seed: u32,
) void {
    var tmp: [TILE_ELEMS]f64 = undefined;
    for (src, 0..) |v, i| tmp[i] = @floatCast(v);
    fwht128F64Inplace(&tmp);
    for (tmp, 0..) |v, i| {
        const sign: f64 = colSign(seed, col_off +% @as(u32, @intCast(i)));
        dst[i] = @floatCast(v * sign);
    }
}

pub fn rotate128Inplace(
    vec: *[TILE_ELEMS]f32,
    col_off: u32,
    seed: u32,
) void {
    rotate128(vec, vec, col_off, seed);
}

pub fn unrotate128Inplace(
    vec: *[TILE_ELEMS]f32,
    col_off: u32,
    seed: u32,
) void {
    unrotate128(vec, vec, col_off, seed);
}

/// 1D FWHT-128 with HI2 column signs over a row-major row of 128-wide blocks.
pub fn rot1d(row: []f32, col_off: u32) !void {
    return rot1dSeed(row, col_off, SEED_COL);
}

pub fn rot1dSeed(row: []f32, col_off: u32, seed: u32) !void {
    if (row.len % TILE_ELEMS != 0) return error.InvalidRotationLength;
    var base: usize = 0;
    while (base < row.len) : (base += TILE_ELEMS) {
        const tile: *[TILE_ELEMS]f32 = row[base..][0..TILE_ELEMS];
        rotate128Inplace(tile, col_off +% @as(u32, @intCast(base)), seed);
    }
}

/// Inverse of `rot1d`: FWHT-128 then column signs over each 128-wide block.
pub fn unrot1d(row: []f32, col_off: u32) !void {
    return unrot1dSeed(row, col_off, SEED_COL);
}

pub fn unrot1dSeed(row: []f32, col_off: u32, seed: u32) !void {
    if (row.len % TILE_ELEMS != 0) return error.InvalidRotationLength;
    var base: usize = 0;
    while (base < row.len) : (base += TILE_ELEMS) {
        const tile: *[TILE_ELEMS]f32 = row[base..][0..TILE_ELEMS];
        unrotate128Inplace(tile, col_off +% @as(u32, @intCast(base)), seed);
    }
}

/// Row RMS over all elements (zero for empty or all-zero rows).
pub fn rowRms(row: []const f32) f32 {
    if (row.len == 0) return 0.0;
    var sum_sq: f64 = 0.0;
    for (row) |x| {
        const v: f64 = @floatCast(x);
        sum_sq += v * v;
    }
    return @floatCast(@sqrt(sum_sq / @as(f64, @floatFromInt(row.len))));
}

/// Weight row scale matching the v6.2 encoder: `rms / sigma_c`; zero rows map
/// to 1.0 so downstream division stays finite.
pub fn rowScaleFromRms(rms: f32, sigma_c: f32) f32 {
    if (!(rms > 0.0) or !(sigma_c > 0.0)) return 1.0;
    return rms / sigma_c;
}

pub fn deriveRowScale(row: []const f32, sigma_c: f32) f32 {
    return rowScaleFromRms(rowRms(row), sigma_c);
}

pub fn rowAmax(row: []const f32) f32 {
    var amax: f32 = 0.0;
    for (row) |x| amax = @max(amax, @abs(x));
    return amax;
}

/// Per-token symmetric int8 scale: `amax / 127`, zero row -> 0.
pub fn rowScaleFromAmax(amax: f32) f32 {
    return if (amax > 0.0) amax / I8_MAX else 0.0;
}

/// Reciprocal int8 scale: `127 / amax`, zero row -> 0 (all quantized values 0).
pub fn rowInvScaleFromAmax(amax: f32) f32 {
    return if (amax > 0.0) I8_MAX / amax else 0.0;
}

fn roundHalfEven(x: f32) f32 {
    const f = @floor(x);
    if (x - f == 0.5) {
        const fi: i64 = @intFromFloat(f);
        return if ((fi & 1) == 0) f else f + 1.0;
    }
    return @round(x);
}

/// Symmetric int8 quantize with round-to-nearest-even and clamp to [-127, 127]
/// (matches `rintf` in the HIP kernels; -128 is never emitted).
pub fn quantizeInt8(x: f32, inv_scale: f32) i8 {
    const scaled = roundHalfEven(x * inv_scale);
    const clamped = std.math.clamp(scaled, -I8_MAX, I8_MAX);
    return @intFromFloat(clamped);
}

pub fn dequantizeInt8(q: i8, scale: f32) f32 {
    return @as(f32, @floatFromInt(q)) * scale;
}

/// Quantizes one token row symmetrically to int8 in place-safe slices and
/// returns its scale. Zero rows produce all-zero codes and scale 0.
pub fn quantizeTokenI8(src: []const f32, dst: []i8) f32 {
    std.debug.assert(src.len == dst.len);
    const amax = rowAmax(src);
    const scale = rowScaleFromAmax(amax);
    const inv_scale = rowInvScaleFromAmax(amax);
    for (src, dst) |x, *q| q.* = quantizeInt8(x, inv_scale);
    return scale;
}

pub fn dequantizeTokenI8(src: []const i8, dst: []f32, scale: f32) void {
    std.debug.assert(src.len == dst.len);
    for (src, dst) |q, *x| x.* = dequantizeInt8(q, scale);
}

fn fillPattern(buf: []f32, seed: u32) void {
    var s: u32 = seed;
    for (buf) |*v| {
        s = s *% 1664525 +% 1013904223;
        const u: f32 = @as(f32, @floatFromInt(s >> 8)) / 16777216.0;
        v.* = (u - 0.5) * 4.0;
    }
}

fn dotF64(a: []const f32, b: []const f32) f64 {
    var acc: f64 = 0.0;
    for (a, b) |x, y| acc += @as(f64, x) * @as(f64, y);
    return acc;
}

fn expectRelL2(expected: []const f32, actual: []const f32, tol: f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (expected, actual) |e, a| {
        const d: f64 = @as(f64, a) - @as(f64, e);
        err_sq += d * d;
        ref_sq += @as(f64, e) * @as(f64, e);
    }
    if (ref_sq == 0.0) {
        try std.testing.expectEqual(@as(f64, 0.0), err_sq);
        return;
    }
    const rel: f32 = @floatCast(@sqrt(err_sq / ref_sq));
    try std.testing.expect(rel < tol);
}

test "FWHT-128 round-trip, orthogonality, and row rotation" {
    var src: [TILE_ELEMS]f32 = undefined;
    var other: [TILE_ELEMS]f32 = undefined;
    fillPattern(&src, 0xC0FFEE);
    fillPattern(&other, 0xBADC0DE);

    const norm_before = dotF64(&src, &src);
    const dot_before = dotF64(&src, &other);

    var fwht_once = src;
    var fwht_twice = src;
    fwht128Inplace(&fwht_once);
    fwht128Inplace(&fwht_twice);
    fwht128Inplace(&fwht_twice);

    // FWHT is orthogonal and self-inverse.
    const norm_after = dotF64(&fwht_once, &fwht_once);
    try std.testing.expectApproxEqRel(norm_before, norm_after, 1e-5);
    try expectRelL2(&src, &fwht_twice, 1e-5);

    var other_fwht = other;
    fwht128Inplace(&other_fwht);
    const dot_after = dotF64(&fwht_once, &other_fwht);
    try std.testing.expectApproxEqAbs(dot_before, dot_after, 1e-4);

    // Column signs plus FWHT round-trips through the inverse ordering.
    var rotated: [TILE_ELEMS]f32 = undefined;
    var restored: [TILE_ELEMS]f32 = undefined;
    rotate128(&src, &rotated, 37, SEED_COL);
    unrotate128(&rotated, &restored, 37, SEED_COL);
    try expectRelL2(&src, &restored, 1e-5);

    // In-place tile and multi-tile row entry points.
    var tile = src;
    rotate128Inplace(&tile, 0, SEED_COL);
    unrotate128Inplace(&tile, 0, SEED_COL);
    try expectRelL2(&src, &tile, 1e-5);

    var row: [2 * TILE_ELEMS]f32 = undefined;
    fillPattern(row[0..TILE_ELEMS], 0x1234);
    fillPattern(row[TILE_ELEMS..], 0x5678);
    const row_orig = row;
    try rot1d(&row, 11);
    try unrot1d(&row, 11);
    try expectRelL2(&row_orig, &row, 1e-5);

    var bad: [127]f32 = @splat(0.0);
    try std.testing.expectError(error.InvalidRotationLength, rot1d(&bad, 0));

    // Zero vector stays zero.
    var zero: [TILE_ELEMS]f32 = @splat(0.0);
    rotate128Inplace(&zero, 0, SEED_COL);
    for (zero) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

test "row scale derivation and zero rows are safe" {
    const uniform: [64]f32 = @splat(2.5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), rowRms(&uniform), 1e-6);
    try std.testing.expectApproxEqAbs(
        @as(f32, 0.5),
        deriveRowScale(&uniform, 5.0),
        1e-6,
    );
    try std.testing.expectApproxEqAbs(
        @as(f32, 0.5),
        rowScaleFromRms(2.5, 5.0),
        1e-6,
    );

    const mixed = [_]f32{ 3.0, -4.0 };
    const expected_rms: f32 = @floatCast(@sqrt(@as(f64, 12.5)));
    try std.testing.expectApproxEqAbs(expected_rms, rowRms(&mixed), 1e-6);
    try std.testing.expectApproxEqAbs(
        expected_rms / 2.5,
        deriveRowScale(&mixed, 2.5),
        1e-6,
    );

    const zero_row: [128]f32 = @splat(0.0);
    try std.testing.expectEqual(@as(f32, 0.0), rowRms(&zero_row));
    try std.testing.expectEqual(@as(f32, 1.0), deriveRowScale(&zero_row, 5.196));
    try std.testing.expectEqual(@as(f32, 1.0), rowScaleFromRms(0.0, 5.196));
    try std.testing.expectEqual(@as(f32, 1.0), deriveRowScale(&[_]f32{}, 5.196));

    // Symmetric int8 token scale derivation, including zero/empty rows.
    try std.testing.expectApproxEqAbs(
        @as(f32, 1.0),
        rowScaleFromAmax(127.0),
        1e-6,
    );
    try std.testing.expectApproxEqAbs(
        @as(f32, 127.0 / 2.0),
        rowInvScaleFromAmax(2.0),
        1e-6,
    );
    try std.testing.expectEqual(@as(f32, 0.0), rowScaleFromAmax(0.0));
    try std.testing.expectEqual(@as(f32, 0.0), rowInvScaleFromAmax(0.0));
    try std.testing.expectEqual(@as(f32, 7.0), rowAmax(&[_]f32{ -7.0, 3.0, -1.0 }));
    try std.testing.expectEqual(@as(f32, 0.0), rowAmax(&zero_row));
}

test "per-token int8 quantize error bound and zero rows" {
    var src: [257]f32 = undefined;
    fillPattern(&src, 0xABCDEF);
    // Scale one element to a known amax so the bound is explicit.
    src[17] = 7.25;

    var q: [src.len]i8 = undefined;
    var deq: [src.len]f32 = undefined;
    const scale = quantizeTokenI8(&src, &q);
    const amax = rowAmax(&src);
    try std.testing.expectApproxEqAbs(amax / 127.0, scale, 1e-6);
    try std.testing.expect(scale > 0.0);

    dequantizeTokenI8(&q, &deq, scale);
    const eps: f32 = 1e-5;
    for (src, &q, deq) |x, qi, d| {
        try std.testing.expect(qi >= -127 and qi <= 127);
        const err = @abs(x - d);
        try std.testing.expect(err <= amax / 254.0 + eps);
    }

    // Rounding ties match rintf (nearest-even) and clamp to [-127, 127].
    try std.testing.expectEqual(@as(i8, 0), quantizeInt8(0.5, 1.0));
    try std.testing.expectEqual(@as(i8, 2), quantizeInt8(1.5, 1.0));
    try std.testing.expectEqual(@as(i8, 2), quantizeInt8(2.5, 1.0));
    try std.testing.expectEqual(@as(i8, 0), quantizeInt8(-0.5, 1.0));
    try std.testing.expectEqual(@as(i8, -2), quantizeInt8(-1.5, 1.0));
    try std.testing.expectEqual(@as(i8, 127), quantizeInt8(1000.0, 1.0));
    try std.testing.expectEqual(@as(i8, -127), quantizeInt8(-1000.0, 1.0));

    // Zero rows are safe: scale 0, all codes 0, dequant all 0.
    const zero_src: [128]f32 = @splat(0.0);
    var zero_q: [128]i8 = undefined;
    var zero_deq: [128]f32 = undefined;
    const zero_scale = quantizeTokenI8(&zero_src, &zero_q);
    try std.testing.expectEqual(@as(f32, 0.0), zero_scale);
    for (zero_q) |v| try std.testing.expectEqual(@as(i8, 0), v);
    dequantizeTokenI8(&zero_q, &zero_deq, zero_scale);
    for (zero_deq) |v| try std.testing.expectEqual(@as(f32, 0.0), v);

    var empty_q: [0]i8 = undefined;
    var empty_deq: [0]f32 = undefined;
    const empty_scale = quantizeTokenI8(&[_]f32{}, &empty_q);
    try std.testing.expectEqual(@as(f32, 0.0), empty_scale);
    dequantizeTokenI8(&empty_q, &empty_deq, empty_scale);
}
