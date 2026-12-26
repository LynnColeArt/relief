//! Single-subject, orthographic relative depth. No learned weights.
//! The top corners and upper sides are assumed to show a smooth backdrop.
const std = @import("std");
const natural = @import("natural.zig");
const disjoint = @import("../plane.zig").disjoint;
const RGB = [3]f32;

pub const Options = struct {
    shading: natural.Options = .{},
    /// Foreground boundary cost in square-root RGB. Raise to reject texture.
    contrast: f32 = 0.09,
    /// Fraction of depth range available to signed shading detail.
    detail: f32 = 0.045,
    /// Optional coverage supplied by the artist, one within the subject.
    mask: ?[]const f32 = null,
};

pub const Report = struct {
    shading: natural.Report,
    foreground_fraction: f32,
    status: enum { estimated, supplied_mask, no_boundary, uncertain_boundary },
};

fn sq(x: f32) f32 {
    return x * x;
}
fn unit(x: f32) f32 {
    return std.math.clamp(x, 0, 1);
}
fn smooth(x: f32) f32 {
    const a = unit(x);
    return a * a * (3 - 2 * a);
}
fn cost(a: RGB, b: RGB, noise: f32) f32 {
    const d = @sqrt((sq(a[0] - b[0]) + sq(a[1] - b[1]) + sq(a[2] - b[2])) / 3);
    return d * d / (d + noise);
}

// Symmetric recursive low-pass, constant continuation at the edges.
pub fn blur(comptime T: type, a: []T, w: usize, radius: f32) void {
    const k = @exp(-1.4 / radius);
    for ([_]usize{ 1, w }) |stride| {
        for (a, 0..) |*v, i| {
            if (i < stride or (stride == 1 and i % w == 0)) continue;
            mix(T, v, a[i - stride], k);
        }
        var i = a.len;
        while (i > 0) {
            i -= 1;
            if (i + stride >= a.len or (stride == 1 and (i + 1) % w == 0)) continue;
            mix(T, &a[i], a[i + stride], k);
        }
    }
}
fn mix(comptime T: type, v: *T, b: T, k: f32) void {
    if (T == f32) v.* += k * (b - v.*) else {
        for (v, b) |*x, y| x.* += k * (y - x.*);
    }
}

fn backdrop(alloc: std.mem.Allocator, w: usize, h: usize, rgb: []const RGB, threshold: f32, alpha: []f32) !void {
    const color = try alloc.alloc(RGB, rgb.len);
    defer alloc.free(color);
    for (color, rgb) |*dst, c| {
        for (dst, c) |*v, t| v.* = @sqrt(t);
    }
    const scale = @as(f32, @floatFromInt(@min(w, h))) / 512;
    blur(RGB, color, w, @max(1, scale * 1.5));
    const noise = 0.009 / scale;
    // A uniform backdrop can support a much finer boundary threshold.
    // Estimate background variation from two narrow strips in the top corners.
    var variation: f32 = 0;
    for (0..@max(1, h / 12)) |y| {
        for (0..@max(1, w / 12)) |x| {
            variation = @max(variation, cost(color[y * w + x], color[0], noise), cost(color[y * w + w - 1 - x], color[w - 1], noise));
        }
    }
    const limit = threshold * (0.14 + 0.41 * smooth(variation / 0.001));
    @memset(alpha, limit * 2);
    for (0..@max(1, h / 2)) |y| {
        alpha[y * w] = 0;
        alpha[y * w + w - 1] = 0;
    }
    for (0..@max(1, w / 6)) |x| {
        alpha[x] = 0;
        alpha[w - 1 - x] = 0;
    }
    // Bounded raster relaxation approximates least accumulated color change
    // from the background seeds. A slow illumination gradient costs little.
    for (0..4) |_| {
        for (alpha, 0..) |*v, i| {
            if (i % w > 0) v.* = @min(v.*, alpha[i - 1] + cost(color[i], color[i - 1], noise));
            if (i >= w) v.* = @min(v.*, alpha[i - w] + cost(color[i], color[i - w], noise));
        }
        var i = alpha.len;
        while (i > 0) {
            i -= 1;
            if ((i + 1) % w != 0) alpha[i] = @min(alpha[i], alpha[i + 1] + cost(color[i], color[i + 1], noise));
            if (i + w < alpha.len) alpha[i] = @min(alpha[i], alpha[i + w] + cost(color[i], color[i + w], noise));
        }
    }
    for (alpha) |*a| a.* = smooth((a.* / limit - 0.45) * 2);
    blur(f32, alpha, w, @max(1, 1.2 * scale));
}

// Chamfer distance to the outline. Do not invent a silhouette along a
// clipped image edge. Approximate convex cross sections by circular arcs.
fn volume(w: usize, alpha: []const f32, d: []f32, r: f32) void {
    const diagonal = 1.41421356237;
    for (alpha, d, 0..) |a, *v, i| {
        const x = i % w;
        v.* = if (a < 0.5) 0 else r;
        if (x > 0) v.* = @min(v.*, d[i - 1] + 1);
        if (i >= w) {
            v.* = @min(v.*, d[i - w] + 1);
            if (x > 0) v.* = @min(v.*, d[i - w - 1] + diagonal);
            if (x + 1 < w) v.* = @min(v.*, d[i - w + 1] + diagonal);
        }
    }
    var j = d.len;
    while (j > 0) {
        j -= 1;
        const x = j % w;
        if (x + 1 < w) d[j] = @min(d[j], d[j + 1] + 1);
        if (j + w < d.len) {
            d[j] = @min(d[j], d[j + w] + 1);
            if (x > 0) d[j] = @min(d[j], d[j + w - 1] + diagonal);
            if (x + 1 < w) d[j] = @min(d[j], d[j + w + 1] + diagonal);
        }
    }
    blur(f32, d, w, @max(1, r * 0.08));
    for (d) |*v| v.* = @sqrt(@max(0, 1 - sq(1 - unit(v.* / r))));
}

/// Linear RGB in [0,1]. All output planes are disjoint, contiguous and
/// row-major. Distance uses Relief's zero-near, one-far convention. Relief
/// and directional support have the same meaning as natural.solve.
pub fn solve(allocator: std.mem.Allocator, w: usize, h: usize, rgb: []const RGB, options: Options, distance: []f32, coverage: []f32, relief: []f32, support: []f32) !Report {
    const n = try std.math.mul(usize, w, h);
    if (w < 2 or h < 2 or rgb.len != n) return error.InvalidShape;
    if (!(options.contrast >= 0.001 and options.contrast <= 1 and options.detail >= 0 and options.detail <= 0.25)) return error.InvalidParameter;
    const outputs = [_][]f32{ distance, coverage, relief, support };
    for (outputs, 0..) |a, i| {
        if (a.len != n) return error.InvalidShape;
        try disjoint(rgb, a);
        for (outputs[0..i]) |b| try disjoint(a, b);
        if (options.mask) |m| try disjoint(m, a);
    }
    if (options.mask) |m| {
        if (m.len != n) return error.InvalidShape;
        for (m) |a| if (!(a >= 0 and a <= 1)) return error.InvalidMask;
    }
    const report = try natural.solve(allocator, w, h, rgb, options.shading, relief, support);
    if (options.mask) |m| @memcpy(coverage, m) else try backdrop(allocator, w, h, rgb, options.contrast, coverage);
    var sum: f64 = 0;
    for (coverage) |a| sum += a;
    const fraction: f32 = @floatCast(sum / @as(f64, @floatFromInt(n)));
    const side: f32 = @floatFromInt(@min(w, h));
    volume(w, coverage, distance, side * 0.20);
    for (distance, coverage, relief, support) |*z, a, d, c| {
        const fine = options.detail * std.math.tanh(d / 3) * (0.4 + 0.6 * c);
        z.* = 1 - a * unit(0.36 + 0.32 * z.* + fine);
    }
    return .{ .shading = report, .foreground_fraction = fraction, .status = if (options.mask != null) .supplied_mask else if (fraction < 0.005) .no_boundary else if (fraction > 0.88 or fraction < 0.06) .uncertain_boundary else .estimated };
}

test "a disk produces a smooth near center and rejects constant fields" {
    const t = std.testing;
    const w = 65;
    const n = w * w;
    var rgb: [n]RGB = undefined;
    var planes: [4][n]f32 = undefined;
    var mask: [n]f32 = undefined;
    const center = n / 2;
    for (&rgb, &mask, 0..) |*p, *a, i| {
        const x = @as(f32, @floatFromInt(i % w)) - 32;
        const y = @as(f32, @floatFromInt(i / w)) - 32;
        a.* = if (x * x + y * y < 14 * 14) 1 else 0;
        p.* = @splat(0.05 + a.* * 0.4);
    }
    const z = &planes[0];
    const alpha = &planes[1];
    const report = try solve(t.allocator, w, w, &rgb, .{ .detail = 0 }, z, alpha, &planes[2], &planes[3]);
    try t.expect(report.status == .estimated);
    try t.expect(z[center] < z[center + 11] and z[center + 11] < z[0]);
    try t.expect(alpha[0] < 0.01 and alpha[center] > 0.99);
    @memset(&rgb, @splat(0.2));
    const flat = try solve(t.allocator, w, w, &rgb, .{}, z, alpha, &planes[2], &planes[3]);
    try t.expect(flat.status == .no_boundary);
    for (z) |d| try t.expectEqual(1, d);
    const supplied = try solve(t.allocator, w, w, &rgb, .{ .mask = &mask }, z, alpha, &planes[2], &planes[3]);
    try t.expect(supplied.status == .supplied_mask);
    try t.expectEqualSlices(f32, &mask, alpha);
    try t.expect(z[center] < z[center + 11] and z[center + 11] < z[0]);
    mask[0] = 2;
    try t.expectError(error.InvalidMask, solve(t.allocator, w, w, &rgb, .{ .mask = &mask }, z, alpha, &planes[2], &planes[3]));
    try t.expectError(error.OverlappingBuffers, solve(t.allocator, w, w, &rgb, .{}, z, z, &planes[2], &planes[3]));
}
