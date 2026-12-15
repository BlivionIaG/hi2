//! LFM3-VL image preprocessing (HF `Lfm3VlImageProcessor`): smart resize to multiples of 32 within the pixel budget,
//! antialiased bicubic resize, (x/255 - 0.5)/0.5 normalisation and patchify into `[N, 3*2*16*16]` f16 rows in
//! 2x2 merge-block order (the single image is repeated over the 2 temporal slots).
const std = @import("std");

pub const patch: u32 = 16;
pub const merge: u32 = 2;
pub const temporal: u32 = 2;
pub const factor: u32 = patch * merge;
pub const min_pixels: u64 = 65536;
pub const max_pixels: u64 = 2097152;
pub const patch_dim: usize = 3 * temporal * patch * patch;

pub const Size = struct { h: u32, w: u32 };

/// Python `round()` (half to even) of v / factor.
fn roundDiv(v: u32) u32 {
    const x: f64 = @as(f64, @floatFromInt(v)) / @as(f64, factor);
    const fl = @floor(x);
    const d = x - fl;
    var r = fl;
    if (d > 0.5 or (d == 0.5 and @mod(fl, 2.0) != 0.0)) r += 1.0;
    return @intFromFloat(r);
}

pub fn smartResizeWithBounds(height: u32, width: u32, min_px: u64, max_px: u64) !Size {
    const hi = @max(height, width);
    const lo = @min(height, width);
    if (lo == 0 or hi / lo > 200) return error.InvalidImageAspect;
    var h_bar = roundDiv(height) * factor;
    var w_bar = roundDiv(width) * factor;
    const area: u64 = @as(u64, h_bar) * w_bar;
    const hf: f64 = @floatFromInt(height);
    const wf: f64 = @floatFromInt(width);
    if (area > max_px) {
        const beta = @sqrt(hf * wf / @as(f64, @floatFromInt(max_px)));
        h_bar = @max(factor, @as(u32, @intFromFloat(@floor(hf / beta / factor))) * factor);
        w_bar = @max(factor, @as(u32, @intFromFloat(@floor(wf / beta / factor))) * factor);
    } else if (area < min_px) {
        const beta = @sqrt(@as(f64, @floatFromInt(min_px)) / (hf * wf));
        h_bar = @as(u32, @intFromFloat(@ceil(hf * beta / factor))) * factor;
        w_bar = @as(u32, @intFromFloat(@ceil(wf * beta / factor))) * factor;
    }
    return .{ .h = h_bar, .w = w_bar };
}

pub fn smartResize(height: u32, width: u32) !Size {
    return smartResizeWithBounds(height, width, min_pixels, max_pixels);
}

pub fn tokenCountWithBounds(width: u32, height: u32, min_px: u64, max_px: u64) u32 {
    const s = smartResizeWithBounds(height, width, min_px, max_px) catch return 0;
    return (s.h / patch) * (s.w / patch) / (merge * merge);
}

/// LLM tokens one image of this size occupies.
pub fn tokenCount(width: u32, height: u32) u32 {
    return tokenCountWithBounds(width, height, min_pixels, max_pixels);
}

fn cubic(x: f64) f64 {
    const a = -0.5;
    const t = @abs(x);
    if (t < 1.0) return ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
    if (t < 2.0) return (((t - 5.0) * a * t) + 8.0 * a) * t - 4.0 * a;
    return 0.0;
}

const Taps = struct { start: u32, w: []f32 }; // weights stored contiguously, `max_taps` per output

/// PIL-style antialiased bicubic weights for resizing `in_n` -> `out_n`.
fn buildTaps(allocator: std.mem.Allocator, in_n: u32, out_n: u32, starts: []u32, weights: []f32, max_taps: usize) !void {
    _ = allocator;
    const scale: f64 = @as(f64, @floatFromInt(in_n)) / @as(f64, @floatFromInt(out_n));
    const fscale = @max(scale, 1.0);
    const support = 2.0 * fscale;
    for (0..out_n) |i| {
        const center = (@as(f64, @floatFromInt(i)) + 0.5) * scale;
        const xmin: i64 = @max(@as(i64, @intFromFloat(center - support + 0.5)), 0);
        const xmax: i64 = @min(@as(i64, @intFromFloat(center + support + 0.5)), @as(i64, in_n));
        const n: usize = @intCast(xmax - xmin);
        var sum: f64 = 0;
        const row = weights[i * max_taps ..][0..max_taps];
        @memset(row, 0);
        for (0..n) |j| {
            const w = cubic((@as(f64, @floatFromInt(xmin + @as(i64, @intCast(j)))) + 0.5 - center) / fscale);
            row[j] = @floatCast(w);
            sum += w;
        }
        for (0..n) |j| row[j] = @floatCast(@as(f64, row[j]) / sum);
        starts[i] = @intCast(xmin);
    }
}

fn clampU8(v: f32) u8 {
    return @intFromFloat(@min(@max(@round(v), 0.0), 255.0));
}

/// RGB u8 [h, w, 3] -> [out_h, out_w, 3] (horizontal pass, then vertical, each rounded to u8 like PIL/torchvision).
pub fn resizeBicubic(allocator: std.mem.Allocator, src: []const u8, w: u32, h: u32, out_w: u32, out_h: u32) ![]u8 {
    const out = try allocator.alloc(u8, @as(usize, out_w) * out_h * 3);
    errdefer allocator.free(out);
    if (w == out_w and h == out_h) {
        @memcpy(out, src);
        return out;
    }
    const taps_x: usize = @intFromFloat(@ceil(2.0 * @max(@as(f64, @floatFromInt(w)) / @as(f64, @floatFromInt(out_w)), 1.0)) * 2 + 2);
    const taps_y: usize = @intFromFloat(@ceil(2.0 * @max(@as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(out_h)), 1.0)) * 2 + 2);
    const sx = try allocator.alloc(u32, out_w);
    defer allocator.free(sx);
    const wx = try allocator.alloc(f32, @as(usize, out_w) * taps_x);
    defer allocator.free(wx);
    const sy = try allocator.alloc(u32, out_h);
    defer allocator.free(sy);
    const wy = try allocator.alloc(f32, @as(usize, out_h) * taps_y);
    defer allocator.free(wy);
    try buildTaps(allocator, w, out_w, sx, wx, taps_x);
    try buildTaps(allocator, h, out_h, sy, wy, taps_y);
    const mid = try allocator.alloc(u8, @as(usize, out_w) * h * 3);
    defer allocator.free(mid);
    for (0..h) |y| {
        for (0..out_w) |x| {
            const wrow = wx[x * taps_x ..][0..taps_x];
            var acc = [3]f32{ 0, 0, 0 };
            for (wrow, 0..) |wt, j| {
                if (wt == 0) continue;
                const p = (y * w + sx[x] + j) * 3;
                acc[0] += wt * @as(f32, @floatFromInt(src[p]));
                acc[1] += wt * @as(f32, @floatFromInt(src[p + 1]));
                acc[2] += wt * @as(f32, @floatFromInt(src[p + 2]));
            }
            const o = (y * out_w + x) * 3;
            mid[o] = clampU8(acc[0]);
            mid[o + 1] = clampU8(acc[1]);
            mid[o + 2] = clampU8(acc[2]);
        }
    }
    for (0..out_h) |y| {
        const wrow = wy[y * taps_y ..][0..taps_y];
        for (0..out_w) |x| {
            var acc = [3]f32{ 0, 0, 0 };
            for (wrow, 0..) |wt, j| {
                if (wt == 0) continue;
                const p = ((sy[y] + j) * out_w + x) * 3;
                acc[0] += wt * @as(f32, @floatFromInt(mid[p]));
                acc[1] += wt * @as(f32, @floatFromInt(mid[p + 1]));
                acc[2] += wt * @as(f32, @floatFromInt(mid[p + 2]));
            }
            const o = (y * out_w + x) * 3;
            out[o] = clampU8(acc[0]);
            out[o + 1] = clampU8(acc[1]);
            out[o + 2] = clampU8(acc[2]);
        }
    }
    return out;
}

pub const Patches = struct { pixels: []u16, grid_h: u32, grid_w: u32 };

/// Normalise and patchify a resized RGB image ([h, w, 3], both multiples of 32) into f16 rows `[grid_h*grid_w, 1536]`
/// in merge-block order; each patch is laid out [channel][temporal][py][px] (frame repeated over `temporal`).
pub fn patchify(allocator: std.mem.Allocator, rgb: []const u8, w: u32, h: u32) !Patches {
    const gh = h / patch;
    const gw = w / patch;
    const n: usize = @as(usize, gh) * gw;
    const out = try allocator.alloc(u16, n * patch_dim);
    errdefer allocator.free(out);
    var t: usize = 0;
    for (0..gh / merge) |by| {
        for (0..gw / merge) |bx| {
            for (0..merge) |my| {
                for (0..merge) |mx| {
                    const row = out[t * patch_dim ..][0..patch_dim];
                    const y0 = (by * merge + my) * patch;
                    const x0 = (bx * merge + mx) * patch;
                    for (0..3) |c| {
                        for (0..temporal) |ti| {
                            for (0..patch) |py| {
                                for (0..patch) |px| {
                                    const v: f32 = @floatFromInt(rgb[((y0 + py) * w + x0 + px) * 3 + c]);
                                    const f: f16 = @floatCast(v / 127.5 - 1.0);
                                    row[((c * temporal + ti) * patch + py) * patch + px] = @bitCast(f);
                                }
                            }
                        }
                    }
                    t += 1;
                }
            }
        }
    }
    return .{ .pixels = out, .grid_h = gh, .grid_w = gw };
}

/// Full pipeline for a decoded RGB image.
pub fn prepare(allocator: std.mem.Allocator, rgb: []const u8, w: u32, h: u32) !Patches {
    const s = try smartResize(h, w);
    const resized = try resizeBicubic(allocator, rgb, w, h, s.w, s.h);
    defer allocator.free(resized);
    return patchify(allocator, resized, s.w, s.h);
}
