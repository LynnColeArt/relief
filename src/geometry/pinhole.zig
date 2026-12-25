//! Pinhole derivatives act on log(Z/Zref) in normalized ray coordinates.
const std = @import("std");
const g = @import("../geometry.zig");
pub const Pinhole = struct {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    pub fn camera(c: Pinhole) !g.Camera {
        if (!std.math.isFinite(c.cx) or !std.math.isFinite(c.cy)) return error.InvalidCalibration;
        const a = g.Camera{ .pitch_x = 1 / c.fx, .pitch_y = 1 / c.fy };
        try a.validate();
        return a;
    }
    pub fn ray(c: Pinhole, u: f64, v: f64) Ray {
        return .{ .x = (u - c.cx) / c.fx, .y = (v - c.cy) / c.fy };
    }
};
pub const Ray = struct {
    x: f64,
    y: f64,
    pub fn normal(r: Ray, p: f64, q: f64) g.Normal {
        const z = -1 - r.x * p - r.y * q;
        const a = 1 / @sqrt(p * p + q * q + z * z);
        return .{ .x = p * a, .y = q * a, .z = z * a };
    }
    pub fn gradient(r: Ray, n: g.Normal) !g.Slope {
        const c = -(n.x * r.x + n.y * r.y + n.z);
        if (!(c > 1e-9 and std.math.isFinite(c))) return error.GrazingNormal;
        return .{ .x = n.x / c, .y = n.y / c };
    }
};
/// First-order propagation for small independent metric standard errors.
pub fn logAnchor(z: f64, reference: f64, sigma: f64) !struct { value: f64, precision: f64 } {
    for ([_]f64{ z, reference, sigma }) |v| if (!(v > 0 and std.math.isFinite(v))) return error.InvalidDepth;
    const precision = (z / sigma) * (z / sigma);
    if (!(precision > 0 and std.math.isFinite(precision))) return error.InvalidDepth;
    return .{ .value = @log(z) - @log(reference), .precision = precision };
}
fn depth(x: f64, y: f64) f64 {
    const a = 1 + x * x + y * y;
    return 8 / (3 + @sqrt(9 - 8 * a));
}
test "ray plane and sphere derivatives, scale gauge, log uncertainty" {
    const t = std.testing;
    const r = Ray{ .x = 0.12, .y = -0.09 };
    const eps = 1e-6;
    const n = g.Normal{ .x = 0.6, .y = 0, .z = -0.8 };
    const p = try r.gradient(n);
    for ([_]f64{ 1, 100 }) |scale| {
        const dz = (@log(scale / (0.8 - 0.6 * (r.x + eps))) - @log(scale / (0.8 - 0.6 * (r.x - eps)))) / (2 * eps);
        try t.expectApproxEqAbs(p.x, dz, 1e-9);
    }
    const x = r.x;
    const y = r.y;
    const z = depth(x, y);
    const m = r.normal((@log(depth(x + eps, y)) - @log(depth(x - eps, y))) / (2 * eps), (@log(depth(x, y + eps)) - @log(depth(x, y - eps))) / (2 * eps));
    try t.expectApproxEqAbs(x * z, m.x, 1e-9);
    try t.expectApproxEqAbs(y * z, m.y, 1e-9);
    try t.expectApproxEqAbs(z - 3, m.z, 1e-9);
    try t.expectEqual(@as(f64, 400), (try logAnchor(2, 1, 0.1)).precision);
}
