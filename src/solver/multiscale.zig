//! Masked orthographic refinement of a zero-near distance prior.
//! Derivatives and light coordinates are image-right and image-down.
const std = @import("std");
const blur = @import("portrait.zig").blur;
const disjoint = @import("../plane.zig").disjoint;
const RGB = [3]f32;

const detail = @import("detail.zig");
pub const Bands = enum(u8) { original, middle, separated };
pub const Options = struct {
    bands: Bands = .original,
    /// Zero returns the masked low-pass control. One uses only pixel spacing.
    levels: u8 = 3,
    /// Optional (Lx/Lz, Ly/Lz). Otherwise compete over a hemisphere grid.
    light: ?[2]f32 = null,
};

pub const Report = struct {
    light: [2]f32 = .{ 0, 0 },
    correlation: f32 = 0,
    refined: bool = false,
};

fn f(x: usize) f32 {
    return @floatFromInt(x);
}
fn unit(x: f32) f32 {
    return std.math.clamp(x, 0, 1);
}

pub const Sample = struct {
    normal: RGB,
    intensity: f32,
};

pub fn normal(z: []const f32, i: usize, dx: usize, dy: usize, factor: f32) RGB {
    const p = (z[i + dx] - z[i - dx]) * factor;
    const q = (z[i + dy] - z[i - dy]) * factor;
    const r = 1 / @sqrt(1 + p * p + q * q);
    return .{ p * r, q * r, r };
}

fn diffuse(n: RGB, l: [2]f32) f32 {
    // The common light normalization is absorbed by the fitted exposure.
    return @max(0, n[0] * l[0] + n[1] * l[1] + n[2]);
}

pub const Fit = struct {
    report: Report = .{},
    gain: f32 = 0,
    ambient: f32 = 0,

    fn compete(best: *Fit, samples: []const Sample, l: [2]f32) void {
        var xx: f64 = 0;
        var xy: f64 = 0;
        var yy: f64 = 0;
        var x: f64 = 0;
        var y: f64 = 0;
        for (samples) |s| {
            const a: f64 = diffuse(s.normal, l);
            const b: f64 = s.intensity;
            x += a;
            y += b;
            xx += a * a;
            xy += a * b;
            yy += b * b;
        }
        const count: f64 = @floatFromInt(samples.len);
        xx -= x * x / count;
        yy -= y * y / count;
        xy -= x * y / count;
        if (xx < count * 1e-6 or yy < count * 1e-6 or xy <= 0) return;
        const score: f32 = @floatCast(xy / @sqrt(xx * yy));
        if (score <= best.report.correlation) return;
        best.* = .{ .report = .{ .light = l, .correlation = score }, .gain = @floatCast(xy / xx), .ambient = @floatCast((y - x * xy / xx) / count) };
    }
};

pub fn estimate(samples: []const Sample, supplied: ?[2]f32) Fit {
    var best: Fit = .{};
    if (samples.len < 16) return best;
    if (supplied) |l| {
        best.compete(samples, l);
    } else {
        best.compete(samples, .{ 0, 0 });
        for (0..16) |i| {
            const a = f(i) * (std.math.pi / 8.0);
            for ([_]f32{ 0.25, 0.5, 1, 2 }) |s| best.compete(samples, .{ s * @cos(a), s * @sin(a) });
        }
    }
    return best;
}

pub const Flux = [2]f32;

// For n=normalize(p,q,1), d(n.L)/dp = nz (Lx - nx n.L).
// A centered difference is skew-adjoint. Zero flux outside valid stencils
// gives the negative gradient by applying the same difference once more.
pub fn relax(w: usize, h: usize, z: []f32, mask: []const f32, image: []const f32, flux: []Flux, fit: Fit, d: usize, side: f32) void {
    const l = fit.report.light;
    const dy = d * w;
    const factor = side / (2 * f(d));
    const rate = 0.45 / (1 + l[0] * l[0] + l[1] * l[1]);
    @memset(flux, .{ 0, 0 });
    for (0..12) |_| {
        for (d..h - d) |y| for (y * w + d..(y + 1) * w - d) |i| {
            if (@min(mask[i], mask[i - d], mask[i + d], mask[i - dy], mask[i + dy]) < 0.5) continue;
            const n = normal(z, i, d, dy, factor);
            const pred = diffuse(n, l);
            const residual = std.math.clamp(pred - (image[i] - fit.ambient) / fit.gain, -0.5, 0.5);
            const k = if (pred > 0) residual * n[2] else 0;
            flux[i] = .{ k * (l[0] - n[0] * pred), k * (l[1] - n[1] * pred) };
        };
        for (d..h - d) |y| for (y * w + d..(y + 1) * w - d) |i| {
            if (mask[i] < 0.5) continue;
            const div = flux[i + d][0] - flux[i - d][0] + flux[i + dy][1] - flux[i - dy][1];
            z[i] = unit(z[i] + 0.5 * rate * f(d) / side * div);
        };
    }
}

/// Linear [0,1] RGB, prior, foreground coverage and disjoint output.
/// With insufficient evidence the original prior is returned unchanged.
pub fn solve(alloc: std.mem.Allocator, w: usize, h: usize, rgb: []const RGB, prior: []const f32, mask: []const f32, options: Options, out: []f32) !Report {
    const n = try std.math.mul(usize, w, h);
    const side = @min(w, h);
    if (side < 16 or rgb.len != n or prior.len != n or mask.len != n or out.len != n) return error.InvalidShape;
    try disjoint(rgb, out);
    try disjoint(prior, out);
    try disjoint(mask, out);
    if (options.levels > 4) return error.InvalidParameter;
    if (options.light) |l| for (l) |v| {
        if (!(@abs(v) <= 4)) return error.InvalidParameter;
    };
    const low = try alloc.alloc(RGB, n);
    defer alloc.free(low);
    for (rgb, prior, mask, low) |c, z, m, *v| {
        if (!(z >= 0 and z <= 1 and m >= 0 and m <= 1)) return error.InvalidParameter;
        for (c) |a| if (!(a >= 0 and a <= 1)) return error.InvalidParameter;
        const intensity = @sqrt(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]);
        v.* = .{ z * m, intensity * m, m };
    }
    const radius = @max(2, f(side) / 48);
    blur(RGB, low, w, radius);
    blur(RGB, low, w, radius);
    for (out, low, mask, prior) |*z, v, m, p| z.* = if (m >= 0.5) unit(v[0] / @max(v[2], 1e-8)) else p;
    if (options.levels == 0) return .{};
    const step = @max(1, side / 64);
    const samples = try alloc.alloc(Sample, (w / step) * (h / step));
    defer alloc.free(samples);
    var count: usize = 0;
    var y: usize = step;
    while (y < h - step) : (y += step) {
        var x: usize = step;
        while (x < w - step) : (x += step) {
            const i = y * w + x;
            if (low[i][2] < 0.85 or @min(mask[i], mask[i - 1], mask[i + 1], mask[i - w], mask[i + w]) < 0.5) continue;
            samples[count] = .{ .normal = normal(out, i, 1, w, f(side) / 2), .intensity = low[i][1] / low[i][2] };
            count += 1;
        }
    }
    var fit = estimate(samples[0..count], options.light);
    if (fit.report.correlation < 0.2 or fit.gain < 0.005) {
        @memcpy(out, prior);
        return fit.report;
    }
    const flux = try alloc.alloc(Flux, n);
    defer alloc.free(flux);
    const image = try alloc.alloc(f32, n);
    defer alloc.free(image);
    var d: usize = @as(usize, 1) << @intCast(options.levels - 1);
    while (d > 0) : (d /= 2) {
        if (d * 2 >= side) continue;
        if (d == 1 and options.bands != .original) {
            detail.middle(w, out, mask, flux);
            if (options.bands == .separated) try detail.refine(alloc, w, h, rgb, out, mask, fit, flux, image);
            break;
        }
        for (image, rgb) |*a, c| a.* = @sqrt(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]);
        blur(f32, image, w, f(d) * 0.8);
        relax(w, h, out, mask, image, flux, fit, d, f(side));
        // Long stencils admit spurious alternating solutions. Smooth only
        // the increment and shrink it toward the prior before prolongation.
        if (d > 1) {
            for (image, out, low, mask) |*a, z, v, m| a.* = if (m >= 0.5) z - unit(v[0] / @max(v[2], 1e-8)) else 0;
            blur(f32, image, w, 0.55 * f(d));
            for (out, image, low, mask) |*z, a, v, m| {
                if (m >= 0.5) z.* = unit(unit(v[0] / @max(v[2], 1e-8)) + 0.55 * a);
            }
        }
    }
    fit.report.refined = true;
    return fit.report;
}

test "opposite lights recover the same signed ripple over a bowl" {
    const t = std.testing;
    const w = 96;
    var rgb: [w * w]RGB = undefined;
    var prior: [w * w]f32 = undefined;
    var mask: [w * w]f32 = @splat(1);
    var truth: [w * w]f32 = undefined;
    var out: [w * w]f32 = undefined;
    for (&prior, &truth, 0..) |*z, *a, i| {
        const x = f(i % w) / w - 0.5;
        const y = f(i / w) / w - 0.5;
        z.* = 0.4 + 0.4 * (x * x + y * y);
        a.* = z.* + 0.004 * @sin(x * 12 * std.math.pi);
    }
    mask[0] = 0;
    for ([_]f32{ -1, 1 }) |sign| {
        for (&rgb, 0..) |*c, i| {
            const j = std.math.clamp(i, w, w * w - w - 1);
            const a = 0.2 + 0.4 * diffuse(normal(&truth, j, 1, w, w / 2), .{ sign, 0 });
            c.* = @splat(a * a);
        }
        const report = try solve(t.allocator, w, w, &rgb, &prior, &mask, .{}, &out);
        try t.expect(report.refined and sign * report.light[0] > 0);
        try t.expectEqual(prior[0], out[0]);
        var dot: f64 = 0;
        for (16..w - 16) |y| for (y * w + 16..(y + 1) * w - 16) |i| {
            dot += (out[i] - prior[i]) * (truth[i] - prior[i]);
        };
        try t.expect(dot > 0);
    }
    @memset(&rgb, @splat(0.25));
    const flat = try solve(t.allocator, w, w, &rgb, &prior, &mask, .{}, &out);
    try t.expect(!flat.refined);
    try t.expectEqualSlices(f32, &prior, &out);
    try t.expectError(error.OverlappingBuffers, solve(t.allocator, w, w, &rgb, &prior, &mask, .{}, &prior));
    try t.expectError(error.InvalidParameter, solve(t.allocator, w, w, &rgb, &prior, &mask, .{ .levels = 5 }, &out));
    mask[0] = std.math.nan(f32);
    try t.expectError(error.InvalidParameter, solve(t.allocator, w, w, &rgb, &prior, &mask, .{}, &out));
}

test "differential band recovers both signs of a ripple and preserves masked pixels" {
    const w = 96;
    const n = w * w;
    var rgb: [n]RGB = undefined;
    var prior: [n]f32 = undefined;
    var truth: [n]f32 = undefined;
    var mask: [n]f32 = @splat(1);
    var mid: [n]f32 = undefined;
    var fine: [n]f32 = undefined;
    for (&prior, &truth, 0..) |*z, *a, i| {
        const x = f(i % w) / w - 0.5;
        const y = f(i / w) / w - 0.5;
        z.* = 0.4 + 0.4 * (x * x + y * y);
        a.* = z.* + 0.001 * @sin(x * 24 * std.math.pi);
        if (i % w < 4) mask[i] = 0;
    }
    for ([_]f32{ -1, 1 }) |sign| {
        for (&rgb, 0..) |*c, i| {
            const j = std.math.clamp(i, w, n - w - 1);
            const light = 0.2 + 0.4 * diffuse(normal(&truth, j, 1, w, w / 2), .{ sign, 0 });
            c.* = @splat(light * light);
        }
        _ = try solve(std.testing.allocator, w, w, &rgb, &prior, &mask, .{ .bands = .middle }, &mid);
        const report = try solve(std.testing.allocator, w, w, &rgb, &prior, &mask, .{ .bands = .separated }, &fine);
        try std.testing.expect(report.refined);
        var agreement: f64 = 0;
        for (fine, 0..) |z, i| {
            if (mask[i] == 0) try std.testing.expectEqual(prior[i], z);
            if (i % w >= 16 and i % w < w - 16 and i / w >= 16 and i / w < w - 16) agreement += (z - mid[i]) * (truth[i] - prior[i]);
        }
        try std.testing.expect(agreement > 0);
    }
    @memset(&rgb, @splat(0.25));
    const fallback = try solve(std.testing.allocator, w, w, &rgb, &prior, &mask, .{ .bands = .separated }, &fine);
    try std.testing.expect(!fallback.refined);
    try std.testing.expectEqualSlices(f32, &prior, &fine);
}
