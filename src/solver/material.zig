//! Conservative portrait preprocessing. Both operations require image support.
const std = @import("std");
const portrait = @import("portrait.zig");
const disjoint = @import("../plane.zig").disjoint;
const RGB = [3]f32;
const Pair = [2]f32;
const Allocator = std.mem.Allocator;
pub const Report = struct { repaired: usize = 0, frequency: Pair = .{ 0, 0 }, amplitude: f32 = 0 };

fn f(x: usize) f32 {
    return @floatFromInt(x);
}
fn dist(c: RGB, b: RGB) f32 {
    var sum: f32 = 0;
    for (c, b) |x, y| {
        const d = @sqrt(x) - @sqrt(y);
        sum += d * d;
    }
    return @sqrt(sum / 3);
}

// Trust a background color only if both seed patches agree. Never remove
// foreground or expand into pixels matching that color.
fn repair(w: usize, rgb: []const RGB, mask: []f32) usize {
    const h = mask.len / w;
    const bg = rgb[0];
    for (0..h / 12) |y| for (0..w / 12) |x| {
        if (@max(dist(rgb[y * w + x], bg), dist(rgb[y * w + w - 1 - x], bg)) > 0.012) return 0;
    };
    var supported: usize = 0;
    for (rgb) |c| supported += @intFromBool(dist(c, bg) > 0.025);
    if (supported < rgb.len / 20 or supported * 5 > 4 * rgb.len) return 0;
    var changed: usize = 0;
    for (rgb, mask) |c, *m| {
        const a = std.math.clamp((dist(c, bg) - 0.012) / 0.013, 0, 1);
        if (a > m.*) {
            changed += @intFromBool(m.* < 0.5 and a >= 0.5);
            m.* = a;
        }
    }
    return changed;
}
const tau = 2 * std.math.pi;
fn phase(x: f32) Pair {
    return .{ @cos(tau * x), @sin(tau * x) };
}
fn power(v: Pair) f32 {
    return v[0] * v[0] + v[1] * v[1];
}
const Sample = struct { x: f32, y: f32, v: f32 };
fn response(points: []const Sample, k: Pair) Pair {
    var v: Pair = .{ 0, 0 };
    for (points) |p| {
        const a = phase(k[0] * p.x + k[1] * p.y);
        v[0] += a[0] * p.v;
        v[1] += a[1] * p.v;
    }
    return .{ 2 * v[0] / f(points.len), 2 * v[1] / f(points.len) };
}

// Search a small central window with a separable Fourier transform. The
// peak is only a proposal. Refine and validate against the full subject.
const side = 100;
fn propose(w: usize, h: usize, signal: []const f32) Pair {
    var best: f32 = 0;
    var k: Pair = .{ 0, 0 };
    var table: [21][side]Pair = undefined;
    for (&table, 0..) |*row, i| for (row, 0..) |*a, j| {
        a.* = phase(f(i) * f(j) / side);
    };
    for (table, 0..) |wave, u| {
        var lines: [side]Pair = @splat(.{ 0, 0 });
        for (&lines, 0..) |*line, y| {
            const start = ((h - side) / 2 + y) * w + (w - side) / 2;
            for (wave, signal[start..][0..side]) |a, v| {
                line[0] += a[0] * v;
                line[1] += a[1] * v;
            }
        }
        for (table, 0..) |column, v| {
            if (u * u + v * v < 25 or u * u + v * v > 400) continue;
            for ([_]f32{ -1, 1 }) |sign| {
                var sum: Pair = .{ 0, 0 };
                for (lines, column) |a, b| {
                    sum[0] += a[0] * b[0] - sign * a[1] * b[1];
                    sum[1] += a[1] * b[0] + sign * a[0] * b[1];
                }
                if (power(sum) > best) {
                    best = power(sum);
                    k = .{ f(u) / side, sign * f(v) / side };
                }
            }
        }
    }
    return k;
}

fn separate(alloc: Allocator, w: usize, h: usize, rgb: []const RGB, mask: []const f32, out: []RGB, r: *Report) !void {
    if (@min(w, h) < side) return;
    const signal = try alloc.alloc(f32, mask.len);
    defer alloc.free(signal);
    const low = try alloc.alloc(Pair, mask.len);
    defer alloc.free(low);
    for (rgb, mask, signal, low) |c, m, *s, *a| {
        s.* = 0.5 * @log(@max(0.002, 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]));
        a.* = .{ s.* * m, m };
    }
    portrait.blur(Pair, low, w, 6);
    const points = try alloc.alloc(Sample, 4096);
    defer alloc.free(points);
    var eligible: usize = 0;
    for (signal, low, mask, 0..) |*s, a, m, i| {
        if (m < 0.9 or a[1] < 0.85) {
            s.* = 0;
            continue;
        }
        s.* = std.math.clamp(s.* - a[0] / a[1], -0.25, 0.25);
        eligible += 1;
        const j = if (eligible <= points.len) eligible - 1 else ((i *% 2654435761) & 0xffffffff) % eligible;
        if (j < points.len) {
            points[j] = .{ .x = f(i % w), .y = f(i / w), .v = s.* };
        }
    }
    const count = @min(eligible, points.len);
    if (count < 1024) return;
    var k = propose(w, h, signal);
    if (power(k) == 0) return;
    var delta: f32 = 0.002;
    var best: f32 = 0;
    var coeff: Pair = .{ 0, 0 };
    for (0..5) |iteration| {
        const center = k;
        const width: usize = if (iteration == 0) 7 else 3;
        for (0..width) |i| for (0..width) |j| {
            const trial = Pair{ center[0] + delta * (f(i) - f(width / 2)), center[1] + delta * (f(j) - f(width / 2)) };
            const v = response(points[0..count], trial);
            if (power(v) > best) {
                best = power(v);
                coeff = v;
                k = trial;
            }
        };
        delta *= 0.4;
    }
    if (best < 0.045 * 0.045 or best > 0.30 * 0.30) return;
    var energy: [4]f32 = @splat(0);
    var gain: [4]f32 = @splat(0);
    var sizes: [4]usize = @splat(0);
    for (points[0..count]) |p| {
        const q: usize = @as(usize, @intFromBool(p.x >= f(w) / 2)) + 2 * @as(usize, @intFromBool(p.y >= f(h) / 2));
        const a = phase(k[0] * p.x + k[1] * p.y);
        const pred = coeff[0] * a[0] + coeff[1] * a[1];
        energy[q] += p.v * p.v;
        gain[q] += pred * (2 * p.v - pred);
        sizes[q] += 1;
    }
    for (sizes, gain, energy) |n, g, e| if (n < 64 or g < 0.06 * e) return;
    r.frequency = k;
    r.amplitude = @sqrt(best);
    for (out, rgb, mask, 0..) |*c, input, m, i| {
        if (m <= 0) continue;
        const a = phase(k[0] * f(i % w) + k[1] * f(i / w));
        const scale = @exp(-2 * m * (coeff[0] * a[0] + coeff[1] * a[1]));
        for (c, input) |*v, x| v.* = @min(1, x * scale);
    }
}

pub fn solve(alloc: Allocator, w: usize, h: usize, rgb: []const RGB, input: []const f32, fix: bool, filter: bool, out: []RGB, mask: []f32) !Report {
    const n = try std.math.mul(usize, w, h);
    if (w < 16 or h < 16 or rgb.len != n or input.len != n or out.len != n or mask.len != n) return error.InvalidShape;
    inline for (.{ out, mask }) |dst| {
        try disjoint(rgb, dst);
        try disjoint(input, dst);
    }
    try disjoint(out, mask);
    for (rgb, input) |c, m| {
        if (!(m >= 0 and m <= 1)) return error.InvalidMask;
        for (c) |v| if (!(v >= 0 and v <= 1)) return error.InvalidColor;
    }
    @memcpy(out, rgb);
    @memcpy(mask, input);
    var r = Report{};
    if (fix) r.repaired = repair(w, rgb, mask);
    if (filter) try separate(alloc, w, h, rgb, mask, out, &r);
    return r;
}

test "mask recovery requires consistent corners and preserves prior coverage" {
    var rgb: [256]RGB = @splat(.{ 0, 0, 0 });
    @memset(rgb[100..140], .{ 1, 1, 1 });
    var mask: [256]f32 = @splat(0);
    mask[50] = 0.8;
    rgb[15] = .{ 1, 0, 0 };
    try std.testing.expectEqual(0, repair(16, &rgb, &mask));
    rgb[15] = rgb[0];
    try std.testing.expectEqual(40, repair(16, &rgb, &mask));
    try std.testing.expectEqual(@as(f32, 0.8), mask[50]);
    var out: [256]RGB = undefined;
    var dst: [256]f32 = undefined;
    const a = std.testing.allocator;
    try std.testing.expectError(error.OverlappingBuffers, solve(a, 16, 16, &rgb, &mask, true, true, &out, &mask));
    rgb[0][0] = std.math.nan(f32);
    try std.testing.expectError(error.InvalidColor, solve(a, 16, 16, &rgb, &mask, true, true, &out, &dst));
}

test "coherent modulation is suppressed while constant color passes unchanged" {
    const n = 128 * 128;
    var rgb: [n]RGB = @splat(.{ 0.3, 0.3, 0.3 });
    const mask: [n]f32 = @splat(1);
    var out: [n]RGB = undefined;
    var dst: [n]f32 = undefined;
    const a = std.testing.allocator;
    const flat = try solve(a, 128, 128, &rgb, &mask, false, true, &out, &dst);
    try std.testing.expectEqual(0, flat.amplitude);
    try std.testing.expectEqualSlices(RGB, &rgb, &out);
    for (&rgb, 0..) |*c, i| {
        const v = 0.3 * @exp(0.26 * phase(0.07 * f(i % 128) - 0.04 * f(i / 128))[1]);
        c.* = .{ v, v, v };
    }
    const r = try solve(a, 128, 128, &rgb, &mask, false, true, &out, &dst);
    try std.testing.expect(r.amplitude > 0.08);
    var err: f32 = 0;
    for (&out) |c| err += (c[0] - 0.3) * (c[0] - 0.3);
    try std.testing.expect(@sqrt(err / n) < 0.02);
}
