//! Opt-in discovery of one upright plane family in a scene map.
const std = @import("std");
const facade = @import("facade.zig");
const natural = @import("natural.zig");
const disjoint = @import("../plane.zig").disjoint;
const RGB = [3]f32;
const Allocator = std.mem.Allocator;
const grid = 24;
const cells = grid * grid;

fn f(i: anytype) f32 {
    return @floatFromInt(i);
}
fn unit(x: f32) f32 {
    return std.math.clamp(x, 0, 1);
}

pub const Report = struct {
    windows: usize = 0,
    gradient: f32 = 0,
    coverage: f32 = 0,
};

const Model = struct {
    // Centered full-frame coordinates, in units of frame width.
    k: f32,
    c: f32,
    x: usize,
    y: usize,
    size: usize,
    fn agrees(a: Model, b: Model) bool {
        return a.k * b.k > 0 and @abs(a.k - b.k) < 0.50 * @max(@abs(a.k), @abs(b.k)) and @abs(a.c - b.c) < 0.12;
    }
    fn contains(m: Model, x: usize, y: usize) bool {
        return x >= m.x and x < m.x + m.size and y >= m.y and y < m.y + m.size;
    }
};

fn proposals(alloc: Allocator, w: usize, h: usize, rgb: []const RGB, models: *[14]Model) !usize {
    const crop = try alloc.alloc(RGB, w * h);
    defer alloc.free(crop);
    var n: usize = 0;
    for ([_]usize{ 4, 3, 2 }) |d| {
        for (0..5 - d) |j| {
            for (0..5 - d) |i| {
                const left = i * w / 4;
                const top = j * h / 4;
                const cw = (i + d) * w / 4 - left;
                const ch = (j + d) * h / 4 - top;
                for (0..ch) |row| {
                    const s = (top + row) * w + left;
                    @memcpy(crop[row * cw ..][0..cw], rgb[s..][0..cw]);
                }
                const r = try facade.solve(alloc, cw, ch, crop[0 .. cw * ch]);
                if (r.status != .estimated or r.inliers < 6) continue;
                const dx = f(left) + (f(cw) - f(w)) / 2;
                const dy = f(top) + (f(ch) - f(h)) / 2;
                const den = f(cw) - r.gradient * dx;
                if (den <= 0) continue;
                const k = r.gradient * f(w) / den;
                if (@abs(k) > 1.9) continue;
                models[n] = .{ .k = k, .c = (r.offset * f(cw) - r.gradient * dy) / den, .x = i * 6, .y = j * 6, .size = d * 6 };
                n += 1;
            }
        }
    }
    return n;
}

fn luma(p: RGB) f32 {
    return @sqrt(0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]);
}

// Validate actual edge directions locally. Require long upright edges
// as well as the converging row family. Use soft support at tile edges.
fn support(alloc: Allocator, w: usize, h: usize, rgb: []const RGB, models: []const Model, best: Model) ![cells]f32 {
    const vertical = try alloc.alloc(bool, w * h);
    defer alloc.free(vertical);
    @memset(vertical, false);
    var upright: [cells]usize = @splat(0);
    var rows: [cells]usize = @splat(0);
    // Rectify converging rows to their center-column intercepts and
    // measure distinct horizontal bins, so texture cannot vote repeatedly.
    var bands: [3072]u32 = @splat(0);
    for (1..h - 1) |y| {
        for (1..w - 1) |x| {
            const i = y * w + x;
            const dx = luma(rgb[i + 1]) - luma(rgb[i - 1]);
            const dy = luma(rgb[i + w]) - luma(rgb[i - w]);

            if (@abs(dx) > 0.07 and @abs(dx) > 3 * @abs(dy)) @memset(vertical[i - 1 .. i + 2], true);
            const sx = (f(x) - (f(w) - 1) / 2) / f(w);
            const sy = (f(y) - (f(h) - 1) / 2) / f(w);
            const slope = (best.k * sy + best.c) / (1 + best.k * sx);
            if (@abs(dy) > 0.06 and @abs(dx + slope * dy) < 0.3 * @abs(dy)) {
                const b = @round((sy - best.c * sx) * f(w) / (1 + best.k * sx)) + 1536;
                if (b >= 1 and b < 3071) bands[@intFromFloat(b)] |= @as(u32, 1) << @intCast(x * grid / w);
            }
        }
    }
    var previous: usize = 0;
    for (1..bands.len - 1) |b| {
        const bits = bands[b - 1] | bands[b] | bands[b + 1];
        if (@popCount(bits) < 9 or b < previous + 5) continue;
        previous = b;
        for (0..grid) |x| {
            if (bits & (@as(u32, 1) << @intCast(x)) == 0) continue;
            const dx = ((f(x) + 0.5) / grid - 0.5) * f(w);
            const y = (f(b) - 1536) * (1 + best.k * dx / f(w)) + best.c * dx + f(h) / 2;
            if (y >= 0 and y < f(h)) rows[@as(usize, @intFromFloat(y)) * grid / h * grid + x] += 1;
        }
    }
    // Count columns with a persistent edge inside a three-pixel strip.
    const radius = h / 8;
    for (0..w) |x| {
        var prefix: [1025]usize = undefined;
        prefix[0] = 0;
        for (0..h) |y| prefix[y + 1] = prefix[y] + @as(usize, @intFromBool(vertical[y * w + x]));
        for (0..grid) |j| {
            const mid = (2 * j + 1) * h / (2 * grid);
            const low = mid -| radius;
            const high = @min(h, mid + radius);
            if ((prefix[high] - prefix[low]) * 5 >= 3 * (high - low)) upright[j * grid + x * grid / w] += 1;
        }
    }
    var map: [cells]f32 = @splat(0);
    for (&map, 0..) |*v, i| {
        const x = i % grid;
        const y = i / grid;
        var scales: u8 = 0;
        for (models) |m| if (best.agrees(m) and m.contains(x, y)) {
            scales |= @as(u8, 1) << @intCast(m.size / 6);
        };
        if (scales == 0) continue;
        var tracks: usize = 0;
        var hits: usize = 0;
        for (x -| 2..@min(grid, x + 3)) |xx| {
            var length: usize = 0;
            for (y -| 2..@min(grid, y + 3)) |yy| {
                const j = yy * grid + xx;
                if (upright[j] > 0) length += 1;
                if (rows[j] > 0) hits += 1;
            }
            if (length >= 2) tracks += 1;
        }
        v.* = unit(f(tracks) / 2) * unit(f(hits) / 10) * (if (@popCount(scales) >= 2) @as(f32, 1) else 0.45);
    }
    for (0..2) |_| {
        const old = map;
        for (&map, 0..) |*a, i| {
            const x = i % grid;
            const y = i / grid;
            const horizontal = old[if (x == 0) i else i - 1] + old[if (x + 1 == grid) i else i + 1];
            const vertical_sum = old[if (y == 0) i else i - grid] + old[if (y + 1 == grid) i else i + grid];
            a.* = (4 * old[i] + horizontal + vertical_sum) / 8;
        }
    }
    return map;
}

fn sample(map: *const [cells]f32, x: usize, y: usize, w: usize, h: usize) f32 {
    const u = std.math.clamp((f(x) + 0.5) * grid / f(w) - 0.5, 0, grid - 1);
    const v = std.math.clamp((f(y) + 0.5) * grid / f(h) - 0.5, 0, grid - 1);
    const a: usize = @intFromFloat(u);
    const b: usize = @intFromFloat(v);
    const i = b * grid + a;
    const j = @min(i + grid, (grid - 1) * grid + a);
    const r = @min(a + 1, grid - 1) - a;
    return std.math.lerp(std.math.lerp(map[i], map[i + r], u - f(a)), std.math.lerp(map[j], map[j + r], u - f(a)), v - f(b));
}

/// Distance is updated in place (0 near). Selection is the actual blend
/// weight. If there is no agreement, selection is zero and distance unchanged.
pub fn refine(alloc: Allocator, w: usize, h: usize, rgb: []const RGB, distance: []f32, selection: []f32, detail: f32) !Report {
    if (w < 48 or h < 48 or w > 1024 or h > 1024 or rgb.len != w * h or distance.len != w * h or selection.len != w * h) return error.InvalidShape;
    if (!(detail >= 0 and detail <= 0.15)) return error.InvalidParameter;
    try disjoint(rgb, distance);
    try disjoint(rgb, selection);
    try disjoint(distance, selection);
    for (distance) |z| if (!(z >= 0 and z <= 1)) return error.InvalidDepth;
    @memset(selection, 0);
    var storage: [14]Model = undefined;
    const models = storage[0..try proposals(alloc, w, h, rgb, &storage)];
    var best: Model = undefined;
    var count: usize = 0;
    for (models) |a| {
        var votes: usize = 0;
        for (models) |b| if (a.agrees(b)) {
            votes += 1;
        };
        if (votes > count) {
            count = votes;
            best = a;
        }
    }
    if (count < 4) return .{};
    var scales: u8 = 0;
    for (models) |m| if (best.agrees(m)) {
        scales |= @as(u8, 1) << @intCast(m.size / 6);
    };
    if (@popCount(scales) < 2) return .{};
    for (models) |a| {
        if (a.k * best.k >= 0) continue;
        var votes: usize = 0;
        for (models) |b| if (a.agrees(b)) {
            votes += 1;
        };
        if (votes >= count) return .{};
    }
    const map = try support(alloc, w, h, rgb, models, best);
    var sum: f64 = 0;
    var near: f64 = 0;
    var centroid: f64 = 0;
    for (selection, distance, 0..) |*a, z, i| {
        a.* = sample(&map, i % w, i / w, w, h);
        sum += a.*;
        near += a.* * (1 - z);
        centroid += a.* * f(i % w);
    }
    const coverage: f32 = @floatCast(sum / f(w * h));
    if (coverage < 0.25) {
        @memset(selection, 0);
        return .{};
    }
    const mean: f32 = @floatCast(near / sum);
    const center: f32 = @floatCast(centroid / sum);
    const slope = best.k / f(w);
    const gain = mean * slope / (1 + slope * (center - (f(w) - 1) / 2));
    const report = Report{ .gradient = best.k, .windows = count, .coverage = coverage };
    if (detail == 0) {
        for (selection, distance, 0..) |a, *z, i| {
            if (a == 0) continue;
            const plane = mean + gain * (f(i % w) - center);
            z.* = std.math.lerp(z.*, 1 - unit(plane), a);
        }
        return report;
    }
    const relief = try alloc.alloc(f32, w * h);
    defer alloc.free(relief);
    const confidence = try alloc.alloc(f32, w * h);
    defer alloc.free(confidence);
    _ = try natural.solve(alloc, w, h, rgb, .{}, relief, confidence);
    // Local scene discontinuities are independent of the shading estimate.
    // Compute a box mean on the original distance before any updates.
    const stride = w + 1;
    const prefix = try alloc.alloc(f64, stride * (h + 1));
    defer alloc.free(prefix);
    @memset(prefix[0..stride], 0);
    for (0..h) |y| {
        var running: f64 = 0;
        prefix[(y + 1) * stride] = 0;
        for (0..w) |x| {
            running += distance[y * w + x];
            prefix[(y + 1) * stride + x + 1] = prefix[y * stride + x + 1] + running;
        }
    }
    const radius = @max(2, @min(w, h) / 32);
    for (selection, distance, relief, confidence, 0..) |a, *z, d, c, i| {
        if (a == 0) continue;
        const plane = mean + gain * (f(i % w) - center);
        const x = i % w;
        const y = i / w;
        const x0 = x -| radius;
        const y0 = y -| radius;
        const x1 = @min(w, x + radius + 1);
        const y1 = @min(h, y + radius + 1);
        const area = prefix[y1 * stride + x1] - prefix[y1 * stride + x0] - prefix[y0 * stride + x1] + prefix[y0 * stride + x0];
        const low: f32 = @floatCast(area / f((x1 - x0) * (y1 - y0)));
        const bump = detail * (0.55 * std.math.tanh((low - z.*) / 0.05) + 0.45 * c * std.math.tanh(d / 3));
        z.* = std.math.lerp(z.*, 1 - unit(plane + bump), a);
    }
    return report;
}

test "flat input abstains without changing depth, invalid inputs fail" {
    const t = std.testing;
    const n = 48 * 48;
    const rgb: [n]RGB = @splat(@splat(0.3));
    var z: [n]f32 = @splat(0.7);
    var selection: [n]f32 = undefined;
    const r = try refine(t.allocator, 48, 48, &rgb, &z, &selection, 0.05);
    try t.expectEqual(0, r.windows);
    for (z, selection) |v, a| {
        try t.expectEqual(0.7, v);
        try t.expectEqual(0, a);
    }
    try t.expectError(error.OverlappingBuffers, refine(t.allocator, 48, 48, &rgb, &z, &z, 0.05));
    try t.expectError(error.InvalidParameter, refine(t.allocator, 48, 48, &rgb, &z, &selection, -1));
    z[0] = std.math.nan(f32);
    try t.expectError(error.InvalidDepth, refine(t.allocator, 48, 48, &rgb, &z, &selection, 0));
}
