// SPDX-License-Identifier: Apache-2.0
//! Native HI2 expert bit-width allocator.
//!
//! This is the Zig equivalent of `tools/dsv41/expert_distribution.py`: it
//! consumes a routing/sensitivity score file and produces a per-expert width
//! plan plus the `name=width` map consumed by `quantize-model --bpw-map`.
//! The solver is part of the hi2 binary; production runs do not depend on the
//! Python helper.

const std = @import("std");

const Row = struct {
    layer: i64,
    expert: i64,
    routing: f64,
    sensitivity: f64,
    score: f64,
    width_index: usize = 0,
    width: f64 = 2.0,
};

const DefaultWidths = [_]f64{
    2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75,
    4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75,
    6.0, 8.0,
};

const ScoreMode = enum { sensitivity, routing_sensitivity };

const Options = struct {
    scores: ?[]const u8 = null,
    out: ?[]const u8 = null,
    map: ?[]const u8 = null,
    name_template: []const u8 = "layers.{layer}.ffn.experts.{expert}.{w}.weight",
    target_bpw: f64 = 2.8,
    route_cap: ?f64 = null,
    score_mode: ScoreMode = .sensitivity,
    widths: [32]f64 = undefined,
    n_widths: usize = DefaultWidths.len,
};

fn usage() void {
    std.debug.print(
        \\usage: hi2-zig expert-plan --scores FILE [options]
        \\  --scores PATH          routing/sensitivity JSON (layers.<id>.experts.<id>)
        \\  --target-bpw F         stored bits/weight target (default 2.8)
        \\  --widths a,b,c         optional codec width ladder
        \\  --route-cap F          routing-weighted width cap (default target + 0.15)
        \\  --score-mode M         sensitivity | routing*sensitivity
        \\  --name-template T      map key template
        \\  --out PATH             write the audited plan JSON
        \\  --bpw-map PATH         write the name=width map
        \\
    , .{});
}

fn parseFloat(v: []const u8) !f64 {
    const x = std.fmt.parseFloat(f64, v) catch return error.InvalidNumber;
    if (!std.math.isFinite(x)) return error.InvalidNumber;
    return x;
}

fn parseArgs(raw: []const []const u8) !Options {
    var o = Options{};
    for (DefaultWidths, 0..) |w, i| o.widths[i] = w;
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        const a = raw[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            usage();
            return error.HelpRequested;
        }
        const take = struct {
            fn next(list: []const []const u8, idx: *usize) ![]const u8 {
                if (idx.* + 1 >= list.len) return error.MissingValue;
                idx.* += 1;
                return list[idx.*];
            }
        };
        const eq = std.mem.indexOfScalar(u8, a, '=');
        const key = if (eq) |p| a[0..p] else a;
        const inline_val = if (eq) |p| a[p + 1 ..] else null;
        if (std.mem.eql(u8, key, "--scores")) {
            o.scores = inline_val orelse try take.next(raw, &i);
        } else if (std.mem.eql(u8, key, "--out")) {
            o.out = inline_val orelse try take.next(raw, &i);
        } else if (std.mem.eql(u8, key, "--bpw-map") or std.mem.eql(u8, key, "--bpw_map")) {
            o.map = inline_val orelse try take.next(raw, &i);
        } else if (std.mem.eql(u8, key, "--name-template")) {
            o.name_template = inline_val orelse try take.next(raw, &i);
        } else if (std.mem.eql(u8, key, "--target-bpw") or std.mem.eql(u8, key, "--target_bpw")) {
            o.target_bpw = try parseFloat(inline_val orelse try take.next(raw, &i));
        } else if (std.mem.eql(u8, key, "--route-cap") or std.mem.eql(u8, key, "--route_cap")) {
            o.route_cap = try parseFloat(inline_val orelse try take.next(raw, &i));
        } else if (std.mem.eql(u8, key, "--score-mode")) {
            const m = inline_val orelse try take.next(raw, &i);
            if (std.mem.eql(u8, m, "routing*sensitivity") or std.mem.eql(u8, m, "routing_sensitivity")) {
                o.score_mode = .routing_sensitivity;
            } else if (std.mem.eql(u8, m, "sensitivity")) {
                o.score_mode = .sensitivity;
            } else return error.InvalidScoreMode;
        } else if (std.mem.eql(u8, key, "--widths")) {
            const spec = inline_val orelse try take.next(raw, &i);
            o.n_widths = 0;
            var it = std.mem.splitScalar(u8, spec, ',');
            while (it.next()) |part| {
                const t = std.mem.trim(u8, part, " \t");
                if (t.len == 0) continue;
                if (o.n_widths >= o.widths.len) return error.TooManyWidths;
                o.widths[o.n_widths] = try parseFloat(t);
                o.n_widths += 1;
            }
            if (o.n_widths < 2) return error.TooFewWidths;
        } else return error.UnknownOption;
    }
    if (o.scores == null) return error.MissingScores;
    if (o.out == null and o.map == null) return error.MissingOutput;
    if (o.target_bpw < o.widths[0] or o.target_bpw > o.widths[o.n_widths - 1]) return error.TargetOutsideLadder;
    return o;
}

fn readJson(alloc: std.mem.Allocator, io: std.Io, path: []const u8) !std.json.Parsed(std.json.Value) {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(256 * 1024 * 1024));
    defer alloc.free(bytes);
    return std.json.parseFromSlice(std.json.Value, alloc, bytes, .{});
}

fn readF64(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |s| try parseFloat(s),
        else => error.InvalidScoreNumber,
    };
}

fn loadRows(alloc: std.mem.Allocator, doc: std.json.Value, mode: ScoreMode) ![]Row {
    const layers = doc.object.get("layers") orelse return error.MissingLayers;
    var rows = std.ArrayList(Row).empty;
    errdefer rows.deinit(alloc);
    var lay_it = layers.object.iterator();
    while (lay_it.next()) |lay_kv| {
        const layer_id = std.fmt.parseInt(i64, lay_kv.key_ptr.*, 10) catch return error.InvalidLayerId;
        const experts = lay_kv.value_ptr.object.get("experts") orelse return error.MissingExperts;
        var exp_it = experts.object.iterator();
        while (exp_it.next()) |exp_kv| {
            const expert_id = std.fmt.parseInt(i64, exp_kv.key_ptr.*, 10) catch return error.InvalidExpertId;
            const e = exp_kv.value_ptr.object;
            const routing = if (e.get("routing")) |v| try readF64(v) else 1.0;
            const sensitivity = if (e.get("sensitivity")) |v| try readF64(v) else 1.0;
            if (routing < 0.0 or sensitivity < 0.0) return error.InvalidScore;
            const score = switch (mode) {
                .sensitivity => sensitivity,
                .routing_sensitivity => routing * sensitivity,
            };
            try rows.append(alloc, .{
                .layer = layer_id,
                .expert = expert_id,
                .routing = routing,
                .sensitivity = sensitivity,
                .score = score,
            });
        }
    }
    return rows.toOwnedSlice(alloc);
}

fn utility(score: f64, width: f64, base: f64) f64 {
    return score * (1.0 - std.math.pow(f64, 2.0, -2.0 * (width - base)));
}

fn allocate(alloc: std.mem.Allocator, rows: []Row, widths: []const f64, target: f64, route_cap_arg: ?f64) !void {
    if (rows.len == 0) return error.NoExperts;
    const base = widths[0];
    for (rows) |*r| {
        r.width_index = 0;
        r.width = base;
    }
    const budget = target * @as(f64, @floatFromInt(rows.len));
    var used = base * @as(f64, @floatFromInt(rows.len));

    // Greedy marginal gain per bit. A linear scan is fine for ~15k experts.
    while (true) {
        var best_gain: f64 = -1e300;
        var best_row: usize = 0;
        var best_next: usize = 0;
        var best_step: f64 = 0;
        for (rows, 0..) |r, i| {
            const n = r.width_index + 1;
            if (n >= widths.len) continue;
            const step = widths[n] - widths[r.width_index];
            if (used + step > budget + 1e-9) continue;
            const gain = utility(r.score, widths[n], base) - utility(r.score, r.width, base);
            const rate = gain / step;
            if (rate > best_gain + 1e-15) {
                best_gain = rate;
                best_row = i;
                best_next = n;
                best_step = step;
            }
        }
        if (best_gain < -1e299) break;
        rows[best_row].width_index = best_next;
        rows[best_row].width = widths[best_next];
        used += best_step;
    }
    _ = alloc;

    // Routing-weighted cap, then re-spend freed total-bit budget on cold experts.
    if (route_cap_arg) |cap| {
        var total_routing: f64 = 0.0;
        for (rows) |r| total_routing += r.routing;
        if (total_routing <= 0.0) total_routing = 1.0;
        var route_width: f64 = 0.0;
        for (rows) |r| route_width += r.routing * r.width;
        route_width /= total_routing;
        while (route_width > cap + 1e-9) {
            var best_loss: f64 = 1e300;
            var best_row: usize = 0;
            var best_prev: usize = 0;
            var best_saved: f64 = 0.0;
            for (rows, 0..) |r, i| {
                if (r.width_index == 0) continue;
                const prev = r.width_index - 1;
                const step = r.width - widths[prev];
                const loss = utility(r.score, r.width, base) - utility(r.score, widths[prev], base);
                const saved = r.routing * step / total_routing;
                if (saved <= 0.0) continue;
                const rate = loss / saved;
                if (rate < best_loss) {
                    best_loss = rate;
                    best_row = i;
                    best_prev = prev;
                    best_saved = saved;
                }
            }
            if (best_loss > 1e299) break;
            used -= rows[best_row].width - widths[best_prev];
            rows[best_row].width_index = best_prev;
            rows[best_row].width = widths[best_prev];
            route_width -= best_saved;
        }
        while (true) {
            var best_gain: f64 = -1e300;
            var best_row: usize = 0;
            var best_next: usize = 0;
            var best_step: f64 = 0;
            var best_route_cost: f64 = 0.0;
            for (rows, 0..) |r, i| {
                if (r.width_index + 1 >= widths.len) continue;
                const n = r.width_index + 1;
                const step = widths[n] - r.width;
                if (used + step > budget + 1e-9) continue;
                const cost = r.routing * step / total_routing;
                if (route_width + cost > cap + 1e-9) continue;
                const gain = utility(r.score, widths[n], base) - utility(r.score, r.width, base);
                const rate = gain / step;
                if (rate > best_gain + 1e-15) {
                    best_gain = rate;
                    best_row = i;
                    best_next = n;
                    best_step = step;
                    best_route_cost = cost;
                }
            }
            if (best_gain < -1e299) break;
            used += best_step;
            route_width += best_route_cost;
            rows[best_row].width_index = best_next;
            rows[best_row].width = widths[best_next];
        }
    }
}

fn writeFile(alloc: std.mem.Allocator, io: std.Io, path: []const u8, bytes: []const u8) !void {
    const f = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    _ = alloc;
    try f.writeStreamingAll(io, bytes);
}

fn appendFmt(alloc: std.mem.Allocator, list: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
    const s = try std.fmt.allocPrint(alloc, fmt, args);
    defer alloc.free(s);
    try list.appendSlice(alloc, s);
}

fn renderName(alloc: std.mem.Allocator, template: []const u8, row: Row, w: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(alloc);
    var i: usize = 0;
    while (i < template.len) {
        if (template[i] == '{') {
            const end = std.mem.indexOfScalarPos(u8, template, i + 1, '}') orelse return error.InvalidTemplate;
            const key = template[i + 1 .. end];
            if (std.mem.eql(u8, key, "layer")) {
                try appendFmt(alloc, &out, "{d}", .{row.layer});
            } else if (std.mem.eql(u8, key, "expert")) {
                try appendFmt(alloc, &out, "{d}", .{row.expert});
            } else if (std.mem.eql(u8, key, "w")) {
                try out.appendSlice(alloc, w);
            } else return error.InvalidTemplate;
            i = end + 1;
        } else {
            try out.append(alloc, template[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(alloc);
}

fn writeOutputs(alloc: std.mem.Allocator, io: std.Io, o: Options, rows: []Row, mean: f64, route_width: f64) !void {
    if (o.map) |path| {
        var buf = std.ArrayList(u8).empty;
        defer buf.deinit(alloc);
        for (rows) |r| {
            var wbuf: [32]u8 = undefined;
            const ws = try std.fmt.bufPrint(&wbuf, "{d:.2}", .{r.width});
            for ([_][]const u8{ "w1", "w2", "w3" }) |w| {
                const name = try renderName(alloc, o.name_template, r, w);
                defer alloc.free(name);
                try appendFmt(alloc, &buf, "{s}={s}\n", .{ name, ws });
            }
        }
        try writeFile(alloc, io, path, buf.items);
    }
    if (o.out) |path| {
        var buf = std.ArrayList(u8).empty;
        defer buf.deinit(alloc);
        try appendFmt(alloc, &buf,
            "{{\"schema\":\"hi2_expert_distribution_v2\",\"target_bpw\":{d},\"mean_bpw\":{d},\"routing_weighted_bpw\":{d},\"experts\":[",
            .{ o.target_bpw, mean, route_width },
        );
        for (rows, 0..) |r, i| {
            if (i != 0) try buf.append(alloc, ',');
            try appendFmt(alloc, &buf,
                "{{\"layer\":{d},\"expert\":{d},\"routing\":{d},\"sensitivity\":{d},\"score\":{d},\"width\":{d}}}",
                .{ r.layer, r.expert, r.routing, r.sensitivity, r.score, r.width },
            );
        }
        try buf.appendSlice(alloc, "]}\n");
        try writeFile(alloc, io, path, buf.items);
    }
}

pub fn run(alloc: std.mem.Allocator, io: std.Io, raw: []const []const u8) !void {
    const o = parseArgs(raw) catch |err| switch (err) {
        error.HelpRequested => return,
        else => return err,
    };
    const doc = try readJson(alloc, io, o.scores.?);
    defer doc.deinit();
    const rows = try loadRows(alloc, doc.value, o.score_mode);
    defer alloc.free(rows);
    try allocate(alloc, rows, o.widths[0..o.n_widths], o.target_bpw, o.route_cap orelse (o.target_bpw + 0.15));

    var mean: f64 = 0.0;
    var total_routing: f64 = 0.0;
    var route_width: f64 = 0.0;
    for (rows) |r| {
        mean += r.width;
        total_routing += r.routing;
        route_width += r.routing * r.width;
    }
    mean /= @as(f64, @floatFromInt(rows.len));
    if (total_routing <= 0.0) total_routing = 1.0;
    route_width /= total_routing;
    try writeOutputs(alloc, io, o, rows, mean, route_width);
    std.debug.print("expert-plan: experts={d} target={d:.3} mean={d:.3} routing_weighted={d:.3}\n", .{
        rows.len, o.target_bpw, mean, route_width,
    });
}
