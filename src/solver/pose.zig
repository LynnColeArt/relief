//! Orthographic registration of a user-supplied bank of smooth head surfaces.
//! Each template is row-major, with normalized nearness in the same units
//! as image width. Euler angles are metadata and never enter the score.
const std = @import("std");
const ms = @import("multiscale.zig");
const blur = @import("portrait.zig").blur;
const disjoint = @import("../plane.zig").disjoint;
const RGB = [3]f32;
const size = 128;
pub const Template = extern struct {
    degrees: RGB,
    coverage: [size * size]f32,
    near: [size * size]f32,
};

pub const Report = struct {
    degrees: RGB,
    light: [2]f32,
    overlap: f32,
    correlation: f32,
    initial_index: usize,
    index: usize,
};

fn f(x: usize) f32 {
    return @floatFromInt(x);
}
fn unit(x: f32) f32 {
    return std.math.clamp(x, 0, 1);
}

const Moments = struct {
    x: f32,
    y: f32,
    area: f32,
    fn measure(m: []const f32, w: usize) !Moments {
        var x: f64 = 0;
        var y: f64 = 0;
        var area: f64 = 0;
        for (m, 0..) |a, i| {
            if (!(a >= 0 and a <= 1)) return error.InvalidMask;
            x += a * f(i % w);
            y += a * f(i / w);
            area += a;
        }
        if (area < 16) return error.EmptyMask;
        return .{ .x = @floatCast(x / area), .y = @floatCast(y / area), .area = @floatCast(area) };
    }
};

const Candidate = struct {
    index: usize = 0,
    scale: f32 = 0,
    tx: f32 = 0,
    ty: f32 = 0,
    overlap: f32 = 0,

    fn sample(c: Candidate, t: *const Template, x: usize, y: usize) [2]f32 {
        const u = f(x) * c.scale + c.tx;
        const v = f(y) * c.scale + c.ty;
        if (u < 0 or v < 0 or u >= size - 1 or v >= size - 1) return .{ 0, 0 };
        const a: usize = @intFromFloat(u);
        const b: usize = @intFromFloat(v);
        const i = b * size + a;
        const dx = u - f(a);
        const dy = v - f(b);
        var pair: [2]f32 = undefined;
        inline for (.{ &t.coverage, &t.near }, 0..) |p, k| {
            const top = p[i] + dx * (p[i + 1] - p[i]);
            const bottom = p[i + size] + dx * (p[i + size + 1] - p[i + size]);
            pair[k] = top + dy * (bottom - top);
        }
        return pair;
    }

    fn register(t: *const Template, index: usize, m: Moments, mask: []const f32, w: usize, h: usize, step: usize) !Candidate {
        const ref = try Moments.measure(&t.coverage, size);
        const s = @sqrt(ref.area / m.area);
        var c = Candidate{ .index = index, .scale = s, .tx = ref.x - s * m.x, .ty = ref.y - s * m.y };
        var intersection: f32 = 0;
        var either: f32 = 0;
        var y: usize = step / 2;
        while (y < h) : (y += step) {
            var x: usize = step / 2;
            while (x < w) : (x += step) {
                const a = c.sample(t, x, y)[0];
                const b = mask[y * w + x];
                intersection += @min(a, b);
                either += @max(a, b);
            }
        }
        c.overlap = intersection / @max(either, 1);
        return c;
    }
};

fn fitLight(w: usize, h: usize, z: []const f32, mask: []const f32, image: []const f32, samples: []ms.Sample) ms.Fit {
    const side = @min(w, h);
    const step = @max(1, side / 80);
    var count: usize = 0;
    var y: usize = step;
    while (y < h - step) : (y += step) {
        var x: usize = step;
        while (x < w - step) : (x += step) {
            const i = y * w + x;
            if (@min(mask[i], mask[i - step], mask[i + step], mask[i - w * step], mask[i + w * step]) < 0.8) continue;
            samples[count] = .{ .normal = ms.normal(z, i, 1, w, f(side) / 2), .intensity = image[i] };
            count += 1;
        }
    }
    return ms.estimate(samples[0..count], null);
}

fn score(c: Candidate, fit: ms.Fit) f32 {
    return c.overlap + fit.report.correlation;
}

/// Outputs include the registered surface before any photometric deformation.
/// Return null on poor overlap or weak evidence, retaining the input depth.
pub fn solve(alloc: std.mem.Allocator, w: usize, h: usize, rgb: []const RGB, prior: []const f32, mask: []const f32, bank: []const Template, base: []f32, out: []f32) !?Report {
    const n = try std.math.mul(usize, w, h);
    const side = @min(w, h);
    if (side < 32 or rgb.len != n or prior.len != n or mask.len != n or base.len != n or out.len != n or bank.len == 0) return error.InvalidShape;
    try disjoint(base, out);
    for ([_][]f32{ base, out }) |dst| {
        try disjoint(rgb, dst);
        try disjoint(prior, dst);
        try disjoint(mask, dst);
        try disjoint(bank, dst);
    }
    const image = try alloc.alloc(f32, n);
    defer alloc.free(image);
    for (rgb, prior, image) |c, p, *a| {
        if (!(p >= 0 and p <= 1)) return error.InvalidParameter;
        for (c) |v| if (!(v >= 0 and v <= 1)) return error.InvalidParameter;
        a.* = @sqrt(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]);
    }
    @memcpy(out, prior);
    @memcpy(base, prior);
    const m = Moments.measure(mask, w) catch |err| switch (err) {
        error.EmptyMask => return null,
        else => return err,
    };
    var shortlist: [3]Candidate = @splat(.{});
    for (bank, 0..) |*t, k| {
        for (t.degrees) |v| if (!std.math.isFinite(v)) return error.InvalidParameter;
        for (&t.near) |v| if (!(v >= 0 and v <= 1)) return error.InvalidParameter;
        var c = try Candidate.register(t, k, m, mask, w, h, @max(1, side / 128));
        for (&shortlist) |*entry| if (c.overlap > entry.overlap) {
            std.mem.swap(Candidate, entry, &c);
        };
    }
    if (shortlist[0].overlap < 0.65) return null;
    const step = @max(1, side / 80);
    const samples = try alloc.alloc(ms.Sample, (w / step) * (h / step));
    defer alloc.free(samples);
    const flux = try alloc.alloc(ms.Flux, n);
    defer alloc.free(flux);
    const planes = try alloc.alloc(f32, try std.math.mul(usize, 4, n));
    defer alloc.free(planes);
    const smooth = planes[0..n];
    const z = planes[n .. 2 * n];
    const start = planes[2 * n .. 3 * n];
    const active = planes[3 * n ..];
    @memcpy(smooth, image);
    blur(f32, smooth, w, @max(1, f(side) / 100));
    var best: ms.Fit = .{};
    var winner: Candidate = .{};
    var best_score: f32 = 0;
    var initial: f32 = 0;
    var initial_index: usize = 0;
    const coarse: usize = if (side >= 256) 4 else 2;
    for (shortlist) |c| {
        if (c.overlap < 0.65) continue;
        const t = &bank[c.index];
        const depth_scale = size / (c.scale * f(side));
        for (start, prior, mask, 0..) |*v, p, a, i| {
            v.* = p;
            if (a < 0.5) continue;
            const pair = c.sample(t, i % w, i / w);
            const weight = unit(2 * pair[0]);
            const target = unit(0.5 - depth_scale * (pair[1] - 0.5));
            v.* = unit(p + weight * (target - p));
        }
        var fit = fitLight(w, h, start, mask, smooth, samples);
        if (fit.gain < 0.005 or fit.report.correlation < 0.2) continue;
        const rigid = score(c, fit);
        if (rigid > initial) {
            initial = rigid;
            initial_index = c.index;
        }
        @memcpy(z, start);
        // Each candidate gets the same deformation budget. Refit exposure
        // and direction on the deformed surface before comparing poses.
        ms.relax(w, h, z, mask, smooth, flux, fit, coarse, f(side));
        for (active, z, start) |*a, v, p| a.* = v - p;
        blur(f32, active, w, 0.55 * f(coarse));
        for (z, start, active, mask) |*v, p, a, mv| v.* = if (mv >= 0.5) unit(p + 0.55 * a) else p;
        fit = fitLight(w, h, z, mask, smooth, samples);
        // Retain rigid evidence so a wrong pose cannot win solely by
        // deforming its normals toward the observed brightness.
        const joint = 0.5 * (rigid + score(c, fit));
        if (fit.gain < 0.005 or fit.report.correlation < 0.2 or joint <= best_score) continue;
        best_score = joint;
        winner = c;
        best = fit;
        @memcpy(base, start);
        @memcpy(out, z);
    }
    if (best_score == 0) return null;
    var d = coarse / 2;
    while (d > 0) : (d /= 2) {
        @memcpy(smooth, image);
        blur(f32, smooth, w, 0.8 * f(d));
        ms.relax(w, h, out, mask, smooth, flux, best, d, f(side));
    }
    return .{ .degrees = bank[winner.index].degrees, .light = best.report.light, .overlap = winner.overlap, .correlation = best.report.correlation, .initial_index = initial_index, .index = winner.index };
}

test "registration selects the matching silhouette and preserves background" {
    const t = std.testing;
    const n = size * size;
    const bank = try t.allocator.alloc(Template, 2);
    defer t.allocator.free(bank);
    var image: [n]RGB = undefined;
    var prior: [n]f32 = @splat(0.65);
    var base: [n]f32 = undefined;
    var out: [n]f32 = undefined;
    var mask: [n]f32 = undefined;
    for (bank, 0..) |*surface, k| {
        surface.degrees = .{ 30 * f(k), 0, 0 };
        for (0..n) |i| {
            const x = f(i % size) / size - 0.5;
            const y = f(i / size) / size - 0.5;
            const r = if (k == 0) x * x + 4 * y * y else 4 * x * x + y * y;
            surface.coverage[i] = if (r < 0.16) 1 else 0;
            surface.near[i] = 0.7 - 0.5 * (x * x + y * y);
            const a = 0.15 + 0.4 * (1 + x) / @sqrt(1 + x * x + y * y);
            image[i] = @splat(a * a);
            mask[i] = surface.coverage[i];
        }
    }
    const report = (try solve(t.allocator, size, size, &image, &prior, &mask, bank, &base, &out)).?;
    try t.expectEqual(1, report.index);
    try t.expect(report.light[0] > 0 and report.overlap > 0.99);
    for (out, mask) |z, a| {
        try t.expect(z >= 0 and z <= 1);
        if (a == 0) try t.expectEqual(@as(f32, 0.65), z);
    }
    try t.expectError(error.OverlappingBuffers, solve(t.allocator, size, size, &image, &prior, &mask, bank, &base, &base));
    @memset(&image, @splat(0.4));
    try t.expect(try solve(t.allocator, size, size, &image, &prior, &mask, bank, &base, &out) == null);
    try t.expectEqualSlices(f32, &prior, &out);
    mask[0] = std.math.nan(f32);
    try t.expectError(error.InvalidMask, solve(t.allocator, size, size, &image, &prior, &mask, bank, &base, &out));
}
