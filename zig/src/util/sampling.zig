const std = @import("std");
const common = @import("common.zig");

pub const SamplingParams = struct {
    max_tokens: u32 = 32,
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    seed: u64 = 0,
    stream: bool = false,
    /// Speech output (LFM3-Omni): 0 = text only, 1 = interleaved text + audio, 2 = audio only (TTS).
    speech: u8 = 0,
};

pub fn randU01FromSeed(seed: u64, step: u64) f32 {
    const z = common.splitmix64Mix(seed ^ (step *% common.SPLITMIX_GAMMA));
    const mant: u32 = @truncate((z >> 40) & 0x00FF_FFFF);
    const u = (@as(f32, @floatFromInt(mant)) + 0.5) / 16777216.0;
    return @min(0.9999999, @max(1.0e-7, u));
}

pub fn nextPrngU01(prng_state: *u64, seed: u64) f64 {
    var x = if (seed != 0) seed ^ prng_state.* else prng_state.*;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    prng_state.* = x *% 0x2545F4914F6CDD1D;
    return @as(f64, @floatFromInt(prng_state.* >> 11)) / @as(f64, 1 << 53);
}

pub inline fn applySoftcap(raw: f32, softcap: f32) f32 {
    if (!(softcap > 0.0)) return raw;
    return @floatCast(std.math.tanh(@as(f64, raw) / @as(f64, softcap)) * @as(f64, softcap));
}

pub inline fn sanitizeLogit(raw: f32) f32 {
    return if (std.math.isNan(raw)) -1.0e30 else raw;
}

pub fn argmaxRawLogits(logits: []const f32) struct { val: f32, idx: u32 } {
    var best_v: f32 = -std.math.inf(f32);
    var best_i: u32 = 0;
    var found = false;
    for (logits, 0..) |raw, i| {
        const v = sanitizeLogit(raw);
        const idx: u32 = @intCast(i);
        if (!found or v > best_v or (v == best_v and idx < best_i)) {
            best_v = v;
            best_i = idx;
            found = true;
        }
    }
    return .{ .val = best_v, .idx = best_i };
}

inline fn floatToOrderedU32(f_in: f32) u32 {
    const f = if (f_in == 0.0) @as(f32, 0.0) else f_in;
    const u: u32 = @bitCast(f);
    return if ((u & 0x8000_0000) != 0) ~u else (u | 0x8000_0000);
}

inline fn orderedU32ToFloat(u: u32) f32 {
    const raw: u32 = if ((u & 0x8000_0000) != 0) (u & 0x7FFF_FFFF) else ~u;
    return @bitCast(raw);
}

fn radixSelectTopKRaw(logits: []const f32, top_k: u32) f32 {
    var rem_k = top_k;
    var prefix: u32 = 0;
    var thresh_u: u32 = 0;
    for (0..4) |pass| {
        const shift: u5 = @intCast((3 - pass) * 8);
        const mask: u32 = if (pass == 0) 0 else (~@as(u32, 0) << @intCast((4 - pass) * 8));
        var cnt: [256]u32 = @splat(0);
        for (logits) |raw| {
            const key = floatToOrderedU32(sanitizeLogit(raw));
            if ((key & mask) == prefix) {
                cnt[(key >> shift) & 0xFF] += 1;
            }
        }
        var acc: u32 = 0;
        var chosen: u32 = 0;
        var bkt: usize = 256;
        while (bkt > 0) {
            bkt -= 1;
            const c = cnt[bkt];
            if (acc + c >= rem_k) {
                chosen = @intCast(bkt);
                rem_k -= acc;
                break;
            }
            acc += c;
        }
        thresh_u = prefix | (chosen << shift);
        prefix = thresh_u;
    }
    return orderedU32ToFloat(thresh_u);
}

pub fn sampleFromLogits(logits: []const f32, sp: SamplingParams, softcap: f32, rand_u: f64) u32 {
    const n = logits.len;
    if (n == 0) return 0;

    // Softcap tanh is strictly monotonic, so greedy argmax skips it completely.
    if (sp.temperature <= 0.0 or sp.top_k == 1) {
        return argmaxRawLogits(logits).idx;
    }

    var raw_max: f32 = -1.0e30;
    var raw_min: f32 = 1.0e30;
    var argmax_i: u32 = 0;
    for (logits, 0..) |raw, i| {
        const v = sanitizeLogit(raw);
        if (v < raw_min) raw_min = v;
        const idx: u32 = @intCast(i);
        if (i == 0 or v > raw_max or (v == raw_max and idx < argmax_i)) {
            raw_max = v;
            argmax_i = idx;
        }
    }

    const raw_thr: f32 = if (sp.top_k > 0 and sp.top_k < n)
        radixSelectTopKRaw(logits, sp.top_k)
    else
        raw_min - 1.0;

    const g_max_64: f64 = applySoftcap(raw_max, softcap);
    const inv_t: f64 = 1.0 / @as(f64, sp.temperature);
    const u: f64 = std.math.clamp(rand_u, @as(f64, 0.0), @as(f64, 0.99999994));

    // Fast path for top_k <= 1024: exact descending sort + top-p + CDF (softcap only <= 1024 candidates).
    if (sp.top_k > 0 and sp.top_k <= 1024) {
        const Cand = struct { v: f64, i: u32 };
        var cands: [1024]Cand = undefined;
        var m_cand: usize = 0;
        for (logits, 0..) |raw, i| {
            const v = sanitizeLogit(raw);
            if (v >= raw_thr) {
                if (m_cand < 1024) {
                    cands[m_cand] = .{ .v = @as(f64, v), .i = @intCast(i) };
                }
                m_cand += 1;
            }
        }
        if (m_cand > 0 and m_cand <= 1024) {
            if (m_cand == 1) return cands[0].i;
            std.mem.sort(Cand, cands[0..m_cand], {}, struct {
                fn lessThan(_: void, x: Cand, y: Cand) bool {
                    return x.v > y.v or (x.v == y.v and x.i < y.i);
                }
            }.lessThan);
            const k_lim = @min(@as(usize, sp.top_k), m_cand);
            var tot_k: f64 = 0.0;
            for (cands[0..k_lim]) |*cd| {
                const sv: f64 = applySoftcap(@floatCast(cd.v), softcap);
                cd.v = @exp((sv - g_max_64) * inv_t);
                tot_k += cd.v;
            }
            var tot_f = tot_k;
            var p_end = k_lim;
            if (sp.top_p > 0.0 and sp.top_p < 1.0 and tot_k > 0.0) {
                const target = @as(f64, sp.top_p) * tot_k;
                var psum: f64 = 0.0;
                p_end = 0;
                while (p_end < k_lim) {
                    psum += cands[p_end].v;
                    p_end += 1;
                    if (psum >= target) break;
                }
                tot_f = psum;
            }
            if (!(tot_f > 0.0)) return cands[0].i;
            const tgt = u * tot_f;
            var cdf: f64 = 0.0;
            var picked = cands[0].i;
            for (cands[0..p_end]) |cd| {
                cdf += cd.v;
                picked = cd.i;
                if (cdf >= tgt) break;
            }
            return picked;
        }
    }

    const l_thr: f32 = applySoftcap(raw_thr, softcap);
    const g_max: f32 = @floatCast(g_max_64);
    var tot_k: f64 = 0.0;
    for (logits) |raw| {
        const rv = sanitizeLogit(raw);
        if (rv >= raw_thr) {
            const v = applySoftcap(rv, softcap);
            tot_k += @exp((@as(f64, v) - g_max_64) * inv_t);
        }
    }

    var final_thr = l_thr;
    if (sp.top_p > 0.0 and sp.top_p < 1.0 and tot_k > 0.0) {
        var lo = l_thr;
        var hi = g_max;
        const target_sum: f64 = @as(f64, sp.top_p) * tot_k;
        for (0..24) |_| {
            const mid = 0.5 * (lo + hi);
            var psum: f64 = 0.0;
            for (logits) |raw| {
                const rv = sanitizeLogit(raw);
                if (rv >= raw_thr) {
                    const v = applySoftcap(rv, softcap);
                    if (v >= mid) psum += @exp((@as(f64, v) - g_max_64) * inv_t);
                }
            }
            if (psum >= target_sum) lo = mid else hi = mid;
        }
        final_thr = lo;
    }

    var tot_f: f64 = 0.0;
    for (logits) |raw| {
        const rv = sanitizeLogit(raw);
        if (rv >= raw_thr) {
            const v = applySoftcap(rv, softcap);
            if (v >= final_thr) tot_f += @exp((@as(f64, v) - g_max_64) * inv_t);
        }
    }
    if (!(tot_f > 0.0)) return argmax_i;

    const tgt = u * tot_f;
    var cdf: f64 = 0.0;
    var picked = argmax_i;
    for (logits, 0..) |raw, i| {
        const rv = sanitizeLogit(raw);
        if (rv >= raw_thr) {
            const v = applySoftcap(rv, softcap);
            if (v >= final_thr) {
                cdf += @exp((@as(f64, v) - g_max_64) * inv_t);
                picked = @intCast(i);
                if (cdf >= tgt) break;
            }
        }
    }
    return picked;
}

test "greedy argmax and softcap sampling basics" {
    const logits = [_]f32{ 1.0, 4.0, 2.5, -1.0 };
    try std.testing.expectEqual(@as(u32, 1), sampleFromLogits(&logits, .{}, 30.0, 0.5));
    try std.testing.expectEqual(@as(u32, 1), sampleFromLogits(&logits, .{ .temperature = 0.8, .top_k = 1 }, 30.0, 0.25));

    const ties = [_]f32{ std.math.nan(f32), 4.0, 2.5, 4.0, -2.0, 0.0, 3.0, 2.0 };
    try std.testing.expectEqual(@as(u32, 1), sampleFromLogits(&ties, .{}, 10.0, 0.5));
    const tok_k = sampleFromLogits(&ties, .{ .temperature = 0.8, .top_k = 3, .top_p = 0.9 }, 10.0, 0.1);
    try std.testing.expect(tok_k == 1 or tok_k == 3 or tok_k == 6);
    const tok_p = sampleFromLogits(&ties, .{ .temperature = 0.7, .top_k = 0, .top_p = 0.8 }, 10.0, 0.2);
    try std.testing.expect(tok_p == 1 or tok_p == 3 or tok_p == 6);
}
