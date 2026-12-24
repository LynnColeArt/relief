//! Transfer functions operate on depth, independently of the color table.
const std = @import("std");

pub const Point = struct { x: f64, y: f64 };

/// Caller-owned cumulative histogram. Keep immutable while a mapping borrows it.
pub const Cdf = struct {
    pub const size = 4096;
    near: f64,
    far: f64,
    counts: [size]usize = @splat(0),
    first: usize = 0,

    pub fn bin(u: f64) usize {
        return @min(size - 1, @as(usize, @intFromFloat(u * size)));
    }

    pub fn finish(self: *Cdf) !void {
        var sum: usize = 0;
        for (&self.counts) |*count| {
            sum += count.*;
            count.* = sum;
            if (self.first == 0) self.first = sum;
        }
        if (sum == 0) return error.NoValidSamples;
    }

    fn position(self: *const Cdf, u: f64) f64 {
        const total = self.counts[size - 1];
        if (total == self.first) return u;
        const n = self.counts[bin(u)] -| self.first;
        return @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(total - self.first));
    }
};

pub const Transfer = union(enum) {
    linear,
    gamma: f64,
    log_depth,
    inverse_depth,
    custom: []const Point,
    equalized: *const Cdf,

    pub fn positive(self: Transfer) bool {
        return self == .log_depth or self == .inverse_depth;
    }

    pub fn validate(self: Transfer, near: f64, far: f64) !void {
        switch (self) {
            .linear => {},
            .gamma => |g| if (!std.math.isFinite(g) or g <= 0) return error.InvalidGamma,
            .log_depth, .inverse_depth => if (near <= 0) return error.NonPositiveRange,
            .custom => |points| {
                if (points.len < 2 or points[0].x != 0 or points[0].y != 0 or
                    points[points.len - 1].x != 1 or points[points.len - 1].y != 1)
                    return error.InvalidCurve;
                for (points[1..], points[0 .. points.len - 1]) |b, a| {
                    if (!(a.x < b.x and a.y <= b.y)) return error.InvalidCurve;
                }
            },
            .equalized => |cdf| if (cdf.near != near or cdf.far != far or cdf.first == 0 or
                cdf.counts[Cdf.size - 1] < cdf.first) return error.InvalidCdf,
        }
    }

    pub fn apply(self: Transfer, a: f64, b: f64, d: f64) f64 {
        if (d <= a) return 0;
        if (d >= b) return 1;
        const u = (d - a) / (b - a);
        const v = switch (self) {
            .linear => u,
            .gamma => |g| std.math.pow(f64, u, g),
            .log_depth => logRatio(d, a) / logRatio(b, a),
            // Equivalent to u * b/d without overflowing b/d for extreme ranges.
            .inverse_depth => ((d - a) / d) / ((b - a) / b),
            .custom => |points| interpolate(points, u),
            .equalized => |cdf| cdf.position(u),
        };
        return std.math.clamp(v, 0, 1);
    }
};

pub fn logRatio(x: f64, a: f64) f64 {
    const delta = (x - a) / a;
    return if (std.math.isFinite(delta)) std.math.log1p(delta) else @log(x) - @log(a);
}

fn interpolate(points: []const Point, u: f64) f64 {
    var left: usize = 0;
    var right = points.len - 1;
    while (right - left > 1) {
        const mid = left + (right - left) / 2;
        if (points[mid].x <= u) left = mid else right = mid;
    }
    const a = points[left];
    const b = points[right];
    return a.y + (b.y - a.y) * ((u - a.x) / (b.x - a.x));
}

const color = @import("../color.zig");
const t = std.testing;

test "analytic landmarks, clipping, monotonicity and final reversal" {
    const points = [_]Point{
        .{ .x = 0, .y = 0 },      .{ .x = 0.25, .y = 0.6 },
        .{ .x = 0.75, .y = 0.6 }, .{ .x = 1, .y = 1 },
    };
    var m = color.Mapping{ .near = 1, .far = 9 };
    const cases = [_]Transfer{ .linear, .{ .gamma = 2 }, .log_depth, .inverse_depth, .{ .custom = &points } };
    for (cases, [_]f64{ 5, 5, 3, 1.8, 5 }, [_]f64{ 0.5, 0.25, 0.5, 0.5, 0.6 }) |curve, depth, expected| {
        m.transfer = curve;
        try m.validate();
        try t.expectApproxEqAbs(expected, m.position(depth), 1e-14);
        try t.expectEqual(0, m.position(0.5));
        try t.expectEqual(1, m.position(12));
        var previous: f64 = 0;
        for (0..4097) |i| {
            const next = m.position(1 + @as(f64, @floatFromInt(i)) / 512);
            try t.expect(previous <= next and next <= 1);
            previous = next;
        }
        m.reverse = true;
        try t.expectApproxEqAbs(1 - expected, m.position(depth), 1e-14);
        m.reverse = false;
    }
    try t.expectEqual(0.3, m.position(2));
    m = .{ .near = 1, .far = 1 + 2 * std.math.floatEps(f64), .transfer = .log_depth };
    try t.expectApproxEqAbs(0.5, m.position(1 + std.math.floatEps(f64)), 1e-14);
}

test "positive depth policy applies to fits, clipping and pixel validity" {
    const depth = color.Depth{ .data = &.{ -3, 0, 1, 2, 4, 8, std.math.nan(f32) }, .width = 7, .height = 1, .stride = 7 };
    const p = color.Palette.init(.inlet);
    for ([_]Transfer{ .log_depth, .inverse_depth }) |curve| {
        const f = try color.fitWithTransfer(depth, null, .{ .percentile = .{ .low = 0, .high = 0.75 } }, curve);
        try t.expectEqual(4, f.stats.?.count);
        try t.expectEqual(1, f.mapping.near);
        try t.expectEqual(4, f.mapping.far);
        const clipped = try f.clipping(depth, null);
        try t.expectEqual(0, clipped.below);
        try t.expectEqual(1, clipped.above);
        try t.expectEqual(f.mapping.invalid, p.sample(f.mapping, 0));
        try t.expectEqual(f.mapping.invalid, p.sample(f.mapping, -3));
        try t.expectError(error.NonPositiveRange, color.fitWithTransfer(depth, null, .{ .fixed = .{ .near = 0, .far = 1 } }, curve));
        try t.expectError(error.NoValidSamples, color.fitWithTransfer(try depth.subview(.{ .x = 0, .y = 0, .width = 2, .height = 1 }), null, .min_max, curve));
    }
}

test "invalid transfers fail before modifying output" {
    var out = [_]color.Pixel{.{ 1, 2, 3, 4 }};
    const before = out;
    const p = color.Palette.init(.grayscale);
    const d = color.Depth{ .data = &.{1}, .width = 1, .height = 1, .stride = 1 };
    const target = color.Target{ .data = &out, .width = 1, .height = 1, .stride = 1 };
    for ([_]f64{ 0, -1, std.math.inf(f64), std.math.nan(f64) }) |g| {
        try t.expectError(error.InvalidGamma, color.renderInto(d, null, target, .{ .near = 0, .far = 1, .transfer = .{ .gamma = g } }, &p));
    }
    var points = [_]Point{ .{ .x = 0, .y = 0 }, .{ .x = 0.2, .y = 0.7 }, .{ .x = 0.5, .y = 0.6 }, .{ .x = 1, .y = 1 } };
    const m = color.Mapping{ .near = 0, .far = 1, .transfer = .{ .custom = &points } };
    try t.expectError(error.InvalidCurve, color.renderInto(d, null, target, m, &p));
    points[1] = .{ .x = 0.5, .y = 0.6 };
    try t.expectError(error.InvalidCurve, m.validate());
    points[1].x = std.math.nan(f64);
    try t.expectError(error.InvalidCurve, m.validate());
    try t.expectEqual(before, out);
}

test "inclusive CDF is frozen across tiles, accounts for ties and ignores invalid samples" {
    var z = [_]f32{ -2, 0.25, 0.25, 0.50, 0.75, 2, std.math.nan(f32) };
    const depth = color.Depth{ .data = &z, .width = 7, .height = 1, .stride = 7 };
    const mask = color.Mask{ .data = &.{ 1, 1, 1, 1, 0, 1, 1 }, .width = 7, .height = 1, .stride = 7 };
    const range = color.Range{ .fixed = .{ .near = 0, .far = 1 } };
    var storage: Cdf = undefined;
    var m = (try color.equalize(depth, mask, range, &storage)).mapping;
    try m.validate();
    try t.expectEqual(0, m.position(0));
    try t.expectEqual(0.5, m.position(0.25));
    try t.expectEqual(0.75, m.position(0.75));
    try t.expectEqual(1, m.position(1));
    const p = color.Palette.init(.grayscale);
    z[2] = 0.5;
    var pixels: [7]color.Pixel = undefined;
    const target = color.Target{ .data = &pixels, .width = 7, .height = 1, .stride = 7 };
    try color.renderInto(depth, mask, target, m, &p);
    const full = pixels;
    const r = color.Rect{ .x = 1, .y = 0, .width = 3, .height = 1 };
    @memset(pixels[1..4], .{ 0, 0, 0, 0 });
    try color.renderInto(try depth.subview(r), try mask.subview(r), try target.subview(r), m, &p);
    try t.expectEqual(full, pixels);
    try t.expectEqual(0.5, m.position(0.25));
    m.far = 2;
    try t.expectError(error.InvalidCdf, m.validate());
    @memset(&z, 0.25);
    const flat = (try color.equalize(depth, null, range, &storage)).mapping;
    try t.expectEqual(0.25, flat.position(0.25));
    const constant = (try color.equalize(depth, null, .min_max, &storage)).mapping;
    try t.expectEqual(0.5, constant.position(0.25));
    @memset(&z, std.math.nan(f32));
    try t.expectError(error.NoValidSamples, color.equalize(depth, null, range, &storage));
}
