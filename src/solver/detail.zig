//! Screened inversion of the high-frequency Lambertian residual.
//! Work in pixel displacements so the step size is resolution independent.
const std = @import("std");
const multi = @import("multiscale.zig");
const blur = @import("portrait.zig").blur;
const RGB = [3]f32;
const Flux = multi.Flux;

fn interior(mask: []const f32, i: usize, w: usize) bool {
    return @min(mask[i], mask[i - 1], mask[i + 1], mask[i - w], mask[i + w]) >= 0.5;
}

// The flux array doubles as a normalized-blur buffer for the mid band.
pub fn middle(w: usize, z: []f32, mask: []const f32, flux: []Flux) void {
    for (flux, z, mask) |*v, a, m| v.* = .{ a * m, m };
    blur(Flux, flux, w, 2);
    blur(Flux, flux, w, 2);
    for (z, flux, mask) |*a, v, m| {
        if (m >= 0.5) a.* = std.math.clamp(v[0] / @max(v[1], 1e-8), 0, 1);
    }
}

/// Freeze the tangent map at the middle band. Only high-pass prediction
/// errors drive the differential solve. Missing samples carry zero flux.
pub fn refine(alloc: std.mem.Allocator, w: usize, h: usize, rgb: []const RGB, z: []f32, mask: []const f32, fit: multi.Fit, flux: []Flux, residual: []f32) !void {
    const side: f32 = @floatFromInt(@min(w, h));
    const l = fit.report.light;
    const tangent = try alloc.alloc(Flux, z.len);
    defer alloc.free(tangent);
    @memset(tangent, .{ 0, 0 });
    @memset(flux, .{ 0, 0 });
    @memset(residual, 0);
    for (1..h - 1) |y| for (y * w + 1..(y + 1) * w - 1) |i| {
        if (!interior(mask, i, w)) continue;
        const n = multi.normal(z, i, 1, w, side / 2);
        const d = n[0] * l[0] + n[1] * l[1] + n[2];
        if (d <= 0) continue;
        const c = rgb[i];
        const intensity = @sqrt(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]);
        residual[i] = std.math.clamp((intensity - fit.ambient) / fit.gain - d, -0.75, 0.75);
        flux[i] = .{ residual[i], 1 };
        tangent[i] = .{ n[2] * (l[0] - n[0] * d), n[2] * (l[1] - n[1] * d) };
    };
    blur(Flux, flux, w, 3);
    for (residual, flux) |*e, v| e.* = std.math.clamp(e.* - v[0] / @max(v[1], 1e-8), -0.35, 0.35);
    @memset(flux, .{ 0, 0 });
    const u = try alloc.alloc(f32, z.len);
    defer alloc.free(u);
    @memset(u, 0);
    const rate = 0.85 / (1 + l[0] * l[0] + l[1] * l[1] + 0.1);
    for (0..10) |_| {
        for (1..h - 1) |y| for (y * w + 1..(y + 1) * w - 1) |i| {
            const a = tangent[i];
            const pred = 0.5 * (a[0] * (u[i + 1] - u[i - 1]) + a[1] * (u[i + w] - u[i - w]));
            const e = pred - residual[i];
            flux[i] = .{ e * a[0], e * a[1] };
        };
        for (1..h - 1) |y| for (y * w + 1..(y + 1) * w - 1) |i| {
            const div = 0.5 * (flux[i + 1][0] - flux[i - 1][0] + flux[i + w][1] - flux[i - w][1]);
            u[i] += rate * (div - 0.1 * u[i]);
        };
    }
    for (z, u, mask) |*v, d, m| {
        if (m >= 0.5) v.* = std.math.clamp(v.* + d / side, 0, 1);
    }
}
