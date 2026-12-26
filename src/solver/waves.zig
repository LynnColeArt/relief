//! Continuous sinusoidal height and slope Jacobians on a unit-pitch tile.
//! The coordinate origin is the center of the pixel centers. There is no
//! periodic boundary condition. Frequencies are cycles across width/height.
const std = @import("std");

/// Cosine coefficient, sine coefficient, horizontal and vertical frequencies.
pub const Mode = [4]f64;

fn scale(n: usize) f64 {
    return 2 * std.math.pi / @as(f64, @floatFromInt(n));
}

/// The first three planes are z, dz/dx, dz/dy. The following planes
/// hold derivatives in [mode][parameter][component][pixel] order.
pub fn evaluate(width: usize, height: usize, modes: []const Mode, out: []f64) !void {
    if (width == 0 or height == 0) return error.InvalidShape;
    const n = try std.math.mul(usize, width, height);
    const planes = try std.math.add(usize, 3, try std.math.mul(usize, 12, modes.len));
    if (out.len != try std.math.mul(usize, n, planes)) return error.ShapeMismatch;
    try @import("../plane.zig").disjoint(modes, out);
    for (modes) |m| for (m) |v| {
        if (!std.math.isFinite(v)) return error.NonFinite;
    };
    const sx = scale(width);
    const sy = scale(height);
    @memset(out[0 .. 3 * n], 0);
    for (modes, 0..) |m, i| {
        const a, const b, const u, const v = m;
        const kx = u * sx;
        const ky = v * sy;
        const jac = out[(3 + 12 * i) * n ..];
        const dc = @cos(kx);
        const ds = @sin(kx);
        for (0..height) |y| {
            const dy = sy * (@as(f64, @floatFromInt(y)) - 0.5 * @as(f64, @floatFromInt(height - 1)));
            var c: f64 = 0;
            var s: f64 = 0;
            for (0..width) |x| {
                const dx = sx * (@as(f64, @floatFromInt(x)) - 0.5 * @as(f64, @floatFromInt(width - 1)));
                // Bound accumulated roundoff on wide images.
                if (x % 128 == 0) {
                    c = @cos(u * dx + v * dy);
                    s = @sin(u * dx + v * dy);
                }
                const z = a * c + b * s;
                const t = b * c - a * s;
                const j = y * width + x;
                out[j] += z;
                out[n + j] += kx * t;
                out[2 * n + j] += ky * t;
                const dz = [_]f64{ c, s, dx * t, dy * t };
                const dt = [_]f64{ -s, c, -dx * z, -dy * z };
                inline for (0..4) |k| {
                    jac[3 * k * n + j] = dz[k];
                    jac[(3 * k + 1) * n + j] = kx * dt[k] + if (k == 2) sx * t else 0;
                    jac[(3 * k + 2) * n + j] = ky * dt[k] + if (k == 3) sy * t else 0;
                }
                const next = c * dc - s * ds;
                s = s * dc + c * ds;
                c = next;
            }
        }
    }
}

test "continuous wave derivatives agree with central differences across recurrence restart" {
    const t = std.testing;
    var modes = [_]Mode{ .{ 0.2, -0.13, 4.5, 0 }, .{ 0.1, 0.25, -6.23, 1.35 } };
    const n = 131 * 3;
    var out: [27 * n]f64 = undefined;
    var plus: [27 * n]f64 = undefined;
    var minus: [27 * n]f64 = undefined;
    try evaluate(131, 3, &modes, &out);
    for (0..8) |i| {
        const v = &modes[i / 4][i % 4];
        const old = v.*;
        v.* = old + 1e-6;
        try evaluate(131, 3, &modes, &plus);
        v.* = old - 1e-6;
        try evaluate(131, 3, &modes, &minus);
        v.* = old;
        for (0..3 * n) |j| try t.expectApproxEqAbs(out[(i + 1) * 3 * n + j], (plus[j] - minus[j]) / 2e-6, 1e-7);
    }
    try t.expectError(error.ShapeMismatch, evaluate(1, 1, &modes, &out));
    modes[0][0] = std.math.nan(f64);
    try t.expectError(error.NonFinite, evaluate(131, 3, &modes, &out));
}
