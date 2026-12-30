//! Perspective convergence on a selected upright plane. Coordinates use the
//! image center as origin and image width as unit on both axes.
const std = @import("std");
const Allocator = std.mem.Allocator;
const RGB = [3]f32;
const max_lines = 48;

fn f(n: anytype) f32 {
    return @floatFromInt(n);
}

pub const Line = struct { slope: f32, intercept: f32, coverage: f32 };

pub const Fit = struct {
    status: enum { insufficient, parallel, ambiguous, estimated } = .insufficient,
    lines: usize = 0,
    inliers: usize = 0,
    /// Inverse depth relative to center is 1 + gradient * x.
    gradient: f32 = 0,
    offset: f32 = 0,

    pub fn relativeInverse(self: Fit, x: f32) ?f32 {
        if (self.status != .estimated or !(@abs(x) <= 0.5)) return null;
        return 1 + self.gradient * x;
    }
    pub fn vanishingPoint(self: Fit) ?[2]f32 {
        if (self.status != .estimated) return null;
        return .{ -1 / self.gradient, -self.offset / self.gradient };
    }
};

const Consensus = struct {
    k: f32,
    c: f32,
    score: f32 = 0,
    count: usize = 0,
    span: f32 = 0,

    fn measure(lines: []const Line, k: f32, c: f32) Consensus {
        var result = Consensus{ .k = k, .c = c };
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        for (lines) |line| {
            const err = @abs(line.slope - (k * line.intercept + c));
            if (err > 0.035) continue;
            result.score += line.coverage * (1 - 0.5 * err / 0.035);
            result.count += 1;
            lo = @min(lo, line.intercept);
            hi = @max(hi, line.intercept);
        }
        result.span = hi - lo;
        return result;
    }
};

// Lines y = m x + b through the same vanishing point satisfy m = k b + c.
// A second strong family with opposite sign makes ownership ambiguous.
fn fit(lines: []const Line, aspect: f32) Fit {
    var result = Fit{ .lines = lines.len };
    var best = Consensus{ .k = 0, .c = 0 };
    var signs = [_]f32{ 0, 0 };
    for (lines, 0..) |a, i| {
        for (lines[0..i]) |b| {
            const db = a.intercept - b.intercept;
            if (@abs(db) < 0.18 * aspect) continue;
            const k = (a.slope - b.slope) / db;
            if (@abs(k) > 1.95) continue;
            const candidate = Consensus.measure(lines, k, a.slope - k * a.intercept);
            if (candidate.count < 4 or candidate.span < 0.25 * aspect) continue;
            if (@abs(k) > 0.08) {
                const side = @intFromBool(k > 0);
                signs[side] = @max(signs[side], candidate.score);
            }
            if (candidate.score > best.score) best = candidate;
        }
    }
    result.inliers = best.count;
    if (best.count < 4) return result;
    var weight: f32 = 0;
    var x: f32 = 0;
    var y: f32 = 0;
    var xx: f32 = 0;
    var xy: f32 = 0;
    for (lines) |l| {
        if (@abs(l.slope - (best.k * l.intercept + best.c)) > 0.035) continue;
        const w = l.coverage;
        weight += w;
        x += w * l.intercept;
        y += w * l.slope;
        xx += w * l.intercept * l.intercept;
        xy += w * l.intercept * l.slope;
    }
    const k = (weight * xy - x * y) / (weight * xx - x * x);
    if (@abs(k) * best.span < 0.075 or @abs(k) < 0.08) {
        result.status = .parallel;
    } else if (!(@abs(k) < 1.95) or signs[@intFromBool(k < 0)] > 0.8 * best.score) {
        result.status = .ambiguous;
    } else {
        result.status = .estimated;
        result.gradient = k;
        result.offset = (y - k * x) / weight;
    }
    return result;
}

const Edge = struct { x: f32, y: f32, slope: f32 };
const Peak = struct { m: f32, b: f32, votes: u32 };
fn stronger(_: void, a: Peak, b: Peak) bool {
    return a.votes > b.votes;
}

/// Estimate one plane from a tightly framed, level-camera crop. Use at most
/// 1024 pixels per side to bound the Hough accumulator. Linear RGB in [0,1].
pub fn solve(alloc: Allocator, w: usize, h: usize, rgb: []const RGB) !Fit {
    return detect(alloc, w, h, rgb, null);
}

fn detect(alloc: Allocator, w: usize, h: usize, rgb: []const RGB, mask: ?[]const bool) !Fit {
    if (w < 24 or h < 24 or w > 1024 or h > 1024 or rgb.len != w * h) return error.InvalidShape;
    const luma = try alloc.alloc(f32, rgb.len);
    defer alloc.free(luma);
    for (rgb, luma) |p, *l| {
        for (p) |v| if (!(v >= 0 and v <= 1)) return error.InvalidColor;
        l.* = @sqrt(0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]);
    }
    const cx = (f(w) - 1) / 2;
    const cy = (f(h) - 1) / 2;
    const bins = h + w + 4;
    const acc = try alloc.alloc(u32, (w + 1) * bins);
    defer alloc.free(acc);
    @memset(acc, 0);
    var edges: std.ArrayList(Edge) = .empty;
    defer edges.deinit(alloc);
    for (1..h - 1) |y| {
        for (1..w - 1) |x| {
            const i = y * w + x;
            if (mask) |m| {
                if (!m[i] or !m[i - w] or !m[i + w] or !m[i - 1] or !m[i + 1] or !m[i - w - 1] or !m[i + w - 1] or !m[i - w + 1] or !m[i + w + 1]) continue;
            }
            const dx = luma[i - w + 1] + 2 * luma[i + 1] + luma[i + w + 1] - luma[i - w - 1] - 2 * luma[i - 1] - luma[i + w - 1];
            const dy = luma[i + w - 1] + 2 * luma[i + w] + luma[i + w + 1] - luma[i - w - 1] - 2 * luma[i - w] - luma[i - w + 1];
            if (@abs(dy) < 0.23 or @abs(dx) > 1.25 * @abs(dy)) continue;
            const e = Edge{ .x = f(x) - cx, .y = f(y) - cy, .slope = -dx / dy };
            try edges.append(alloc, e);
            const start: usize = @intFromFloat(@max(0, (e.slope + 0.7) * 0.5 * f(w)));
            const stop: usize = @intFromFloat(@min(f(w), (e.slope + 1.3) * 0.5 * f(w)));
            for (start..stop + 1) |j| {
                const m = 2 * f(j) / f(w) - 1;
                const bin: usize = @intFromFloat(@round(e.y - m * e.x + cy + f(w) / 2 + 2));
                acc[j * bins + bin] += 1;
            }
        }
    }
    var peaks: std.ArrayList(Peak) = .empty;
    defer peaks.deinit(alloc);
    for (0..w + 1) |j| {
        for (1..bins - 1) |k| {
            const i = j * bins + k;
            const v = acc[i];
            if (v < w / 5 or v <= acc[i - 1] or v < acc[i + 1]) continue;
            if ((j > 0 and acc[i - bins] >= v) or (j < w and acc[i + bins] > v)) continue;
            try peaks.append(alloc, .{ .m = 2 * f(j) / f(w) - 1, .b = f(k) - cy - f(w) / 2 - 2, .votes = v });
        }
    }
    std.mem.sortUnstable(Peak, peaks.items, {}, stronger);
    var lines: [max_lines]Line = undefined;
    var n: usize = 0;
    candidates: for (peaks.items[0..@min(160, peaks.items.len)]) |p| {
        for (lines[0..n]) |l| if (@abs(l.intercept * f(w) - p.b) < 4 and @abs(l.slope - p.m) < 0.05) continue :candidates;
        var columns: std.StaticBitSet(1024) = .empty;
        var sx: f32 = 0;
        var sy: f32 = 0;
        var sxx: f32 = 0;
        var sxy: f32 = 0;
        var count: f32 = 0;
        for (edges.items) |e| {
            if (@abs(e.slope - p.m) > 0.3 or @abs(e.y - p.m * e.x - p.b) > 1.4) continue;
            columns.set(@intFromFloat(e.x + cx));
            sx += e.x;
            sy += e.y;
            sxx += e.x * e.x;
            sxy += e.x * e.y;
            count += 1;
        }
        const coverage = f(columns.count()) / f(w);
        if (coverage < 0.28) continue;
        const m = (count * sxy - sx * sy) / (count * sxx - sx * sx);
        lines[n] = .{ .slope = m, .intercept = (sy - m * sx) / (count * f(w)), .coverage = coverage };
        n += 1;
        if (n == max_lines) break;
    }
    return fit(lines[0..n], f(h) / f(w));
}

/// Replace a selected upright plane in a zero-near scene map. The selection
/// is binary at 0.5. Keep the selected mean nearness and all exterior pixels.
/// Returned coordinates refer to the selection's bounding box.
pub fn refine(alloc: Allocator, w: usize, h: usize, rgb: []const RGB, mask: []const f32, distance: []f32) !Fit {
    const n = try std.math.mul(usize, w, h);
    if (n == 0 or rgb.len != n or mask.len != n or distance.len != n) return error.InvalidShape;
    const disjoint = @import("../plane.zig").disjoint;
    try disjoint(rgb, distance);
    try disjoint(mask, distance);
    var left = w;
    var right: usize = 0;
    var top = h;
    var bottom: usize = 0;
    var sum: f64 = 0;
    var sumx: f64 = 0;
    var count: usize = 0;
    for (mask, distance, 0..) |a, z, i| {
        if (!(a >= 0 and a <= 1)) return error.InvalidMask;
        if (a < 0.5) continue;
        if (!(z >= 0 and z <= 1)) return error.InvalidDepth;
        left = @min(left, i % w);
        right = @max(right, i % w + 1);
        top = @min(top, i / w);
        bottom = @max(bottom, i / w + 1);
        sum += 1 - z;
        sumx += @floatFromInt(i % w);
        count += 1;
    }
    if (count == 0 or right - left < 24 or bottom - top < 24) return .{};
    const width = right - left;
    const height = bottom - top;
    if (width > 1024 or height > 1024) return error.InvalidShape;
    const crop = try alloc.alloc(RGB, width * height);
    defer alloc.free(crop);
    const selected = try alloc.alloc(bool, crop.len);
    defer alloc.free(selected);
    for (crop, selected, 0..) |*p, *a, i| {
        const index = (top + i / width) * w + left + i % width;
        p.* = rgb[index];
        a.* = mask[index] >= 0.5;
    }
    const model = try detect(alloc, width, height, crop, selected);
    if (model.status != .estimated) return model;
    const mean: f32 = @floatCast(sum / @as(f64, @floatFromInt(count)));
    const xmean: f32 = @floatCast(sumx / @as(f64, @floatFromInt(count)));
    const center = f(left) + (f(width) - 1) / 2;
    const slope = model.gradient / f(width);
    const scale = mean / (1 + slope * (xmean - center));
    // Bound the display slope without clipping a plateau at the near end.
    const extent = if (slope > 0) f(right - 1) - xmean else xmean - f(left);
    const gain = @min(scale, (1 - mean) / (@abs(slope) * extent));
    for (mask, distance, 0..) |a, *z, i| {
        if (a >= 0.5) z.* = std.math.clamp(1 - mean - gain * slope * (f(i % w) - xmean), 0, 1);
    }
    return model;
}

test "parallel rows abstain and signed convergence recovers the vanishing point" {
    const t = std.testing;
    var lines: [7]Line = undefined;
    for ([_]f32{ 0, -0.8, 0.8 }) |k| {
        for (&lines, 0..) |*line, i| {
            const b = 0.1 * (f(i) - 3);
            line.* = .{ .intercept = b, .slope = k * b + 0.1, .coverage = 1 };
        }
        const model = fit(&lines, 1);
        if (k == 0) {
            try t.expect(model.status == .parallel and model.vanishingPoint() == null);
        } else {
            try t.expectApproxEqAbs(-1 / k, model.vanishingPoint().?[0], 0.001);
            try t.expectApproxEqAbs(1 + k / 2, model.relativeInverse(0.5).?, 0.001);
        }
    }
}

test "mask refinement preserves unselected pixels and abstains on flat color" {
    const t = std.testing;
    const pixels: [1024][3]f32 = @splat(@splat(0.1));
    var mask: [1024]f32 = @splat(1);
    var z: [1024]f32 = @splat(0.4);
    const r = try refine(t.allocator, 32, 32, &pixels, &mask, &z);
    try t.expect(r.status == .insufficient);
    for (z) |v| try t.expectEqual(0.4, v);
    mask[0] = -1;
    try t.expectError(error.InvalidMask, refine(t.allocator, 32, 32, &pixels, &mask, &z));
}
