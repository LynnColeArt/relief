//! Diffuse model diagnostics and optional chromatic reflectance suppression.
const std = @import("std");
const disjoint = @import("../plane.zig").disjoint;
const ms = @import("multiscale.zig");
const blur = @import("portrait.zig").blur;
const RGB = [3]f32;
pub const Maps = struct {
    residual: []f32,
    observability: []f32,
    membership: []f32,
    ambiguity: []f32,
};
fn unit(v: f32) f32 {
    return std.math.clamp(v, 0, 1);
}
fn intensity(c: RGB) f32 {
    return @sqrt(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]);
}
fn chroma(c: RGB) [2]f32 {
    const sum = @max(0.001, c[0] + c[1] + c[2]);
    return .{ c[0] / sum, c[2] / sum };
}
fn supported(w: usize, m: []const f32, i: usize) bool {
    return i >= w and i + w < m.len and i % w != 0 and i % w + 1 < w and @min(m[i], m[i - w], m[i + w], m[i - 1], m[i + 1]) >= 0.5;
}
/// All outputs are disjoint. A rejected fit leaves observation support
/// and residuals zero. Chroma correction does not require a lighting fit.
pub fn solve(a: std.mem.Allocator, w: usize, h: usize, rgb: []const RGB, z: []const f32, m: []const f32, maps: Maps, corrected: ?[]RGB) !ms.Report {
    const n = try std.math.mul(usize, w, h);
    if (w < 3 or h < 3 or rgb.len != n or z.len != n or m.len != n) return error.InvalidShape;
    const planes = [_][]f32{ maps.residual, maps.observability, maps.membership, maps.ambiguity };
    if (corrected) |dst| {
        if (dst.len != n) return error.InvalidShape;
        inline for (.{ rgb, z, m }) |src| try disjoint(src, dst);
    }
    for (planes, 0..) |dst, i| {
        if (dst.len != n) return error.InvalidShape;
        inline for (.{ rgb, z, m }) |src| try disjoint(src, dst);
        if (corrected) |out| try disjoint(out, dst);
        for (planes[0..i]) |prev| try disjoint(prev, dst);
    }
    const low = try a.alloc([4]f32, n);
    defer a.free(low);
    const side = @min(w, h);
    const factor = @as(f32, @floatFromInt(side)) / 2;
    const stride = @max(1, side / 80);
    const samples = try a.alloc(ms.Sample, (1 + w / stride) * (1 + h / stride));
    defer a.free(samples);
    var count: usize = 0;
    for (rgb, m, z, low, 0..) |c, alpha, depth, *v, i| {
        if (!(alpha >= 0 and alpha <= 1 and depth >= 0 and depth <= 1)) return error.InvalidParameter;
        for (c) |x| if (!(x >= 0 and x <= 1)) return error.InvalidColor;
        const uv = chroma(c);
        const y = intensity(c);
        v.* = .{ alpha * uv[0], alpha * uv[1], alpha * y, alpha };
        if (i % w % stride == 0 and (i / w) % stride == 0 and supported(w, m, i)) {
            samples[count] = .{ .normal = ms.normal(z, i, 1, w, factor), .intensity = y };
            count += 1;
        }
    }
    blur([4]f32, low, w, 4);
    const fit = ms.estimate(samples[0..count], null);
    const valid = fit.report.correlation >= 0.2 and fit.gain >= 0.005;
    const l = fit.report.light;
    for (rgb, m, low, 0..) |c, alpha, v, i| {
        const y = intensity(c);
        const inv = 1 / @max(v[3], 0.001);
        const uv = chroma(c);
        const dc = @abs(uv[0] - v[0] * inv) + @abs(uv[1] - v[1] * inv);
        const gate = unit((dc - 0.012) / 0.055) * unit((v[3] - 0.8) * 10) * alpha * unit(y * 10);
        maps.membership[i] = @abs(2 * alpha - 1) * unit(1 - @abs(v[3] - alpha));
        maps.residual[i] = 0;
        maps.observability[i] = 0;
        if (valid and supported(w, m, i)) {
            const normal = ms.normal(z, i, 1, w, factor);
            const p = @max(0, normal[0] * l[0] + normal[1] * l[1] + normal[2]);
            maps.residual[i] = @abs(y - (fit.ambient + fit.gain * p));
            const dx = l[0] - normal[0] * p;
            const dy = l[1] - normal[1] * p;
            const sensitivity = normal[2] * @sqrt(dx * dx + dy * dy);
            if (p > 0) maps.observability[i] = unit(fit.report.correlation) * sensitivity / (0.3 + sensitivity);
        }
        maps.ambiguity[i] = @max(gate, alpha * unit(5 * maps.residual[i]));
        if (corrected) |out| {
            const ratio = std.math.clamp(v[2] * inv / @max(0.001, y), 0.55, 1.8);
            const gain = 1 + gate * (ratio - 1);
            for (c, &out[i]) |x, *dst| dst.* = unit(x * gain * gain);
        }
    }
    var report = fit.report;
    report.refined = valid;
    return report;
}

test "neutral shading survives chromatic correction and weak fits abstain" {
    const t = std.testing;
    var rgb: [256]RGB = @splat(.{ 0.4, 0.4, 0.4 });
    rgb[99] = .{ 0.1, 0.1, 0.1 };
    rgb[150] = .{ 0.5, 0.05, 0.03 };
    const z: [256]f32 = @splat(0.5);
    const m: [256]f32 = @splat(1);
    var maps: [4][256]f32 = undefined;
    var out: [256]RGB = undefined;
    const fit = try solve(t.allocator, 16, 16, &rgb, &z, &m, .{ .residual = &maps[0], .observability = &maps[1], .membership = &maps[2], .ambiguity = &maps[3] }, &out);
    try t.expect(!fit.refined and maps[1][99] == 0 and maps[3][150] > 0.5);
    try t.expectEqual(rgb[99], out[99]);
    try t.expect(out[150][1] > rgb[150][1]);
}
