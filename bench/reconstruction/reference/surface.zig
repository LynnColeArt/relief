//! Continuous geometry in pixel-pitch units. No inverse stencils.
const std = @import("std");
const tau = 2 * std.math.pi;

pub const Sample = struct {
    z: f64,
    dx: f64,
    dy: f64,

    pub fn normal(s: Sample) [3]f64 {
        const d = @sqrt(1 + s.dx * s.dx + s.dy * s.dy);
        return .{ s.dx / d, s.dy / d, -1 / d };
    }
};

pub const Grid = struct {
    width: usize,
    height: usize,
    hx: f64 = 1,
    hy: f64 = 1,

    pub fn wave(self: Grid, m: i32, n: i32, amplitude: f64, phase: f64) Surface {
        return .{ .wave = .{
            .kx = tau * @as(f64, @floatFromInt(m)) / (@as(f64, @floatFromInt(self.width)) * self.hx),
            .ky = tau * @as(f64, @floatFromInt(n)) / (@as(f64, @floatFromInt(self.height)) * self.hy),
            .amplitude = amplitude,
            .phase = phase,
        } };
    }
};

pub const Surface = union(enum) {
    plane: struct { offset: f64 = 0, p: f64 = 0, q: f64 = 0 },
    wave: struct { kx: f64, ky: f64, amplitude: f64, phase: f64 },
    quadratic: struct { p: f64 = 0, q: f64 = 0, a: f64, b: f64, d: f64 },
    cap: struct { radius: f64, cylinder: bool = false },
    ridge: struct { amplitude: f64, sigma: f64 },

    /// Coordinates are physical offsets from the chosen origin. A cap omits its grazing rim.
    pub fn at(self: Surface, x: f64, y: f64) ?Sample {
        switch (self) {
            .plane => |v| return .{ .z = v.offset + v.p * x + v.q * y, .dx = v.p, .dy = v.q },
            .wave => |v| {
                const angle = v.kx * x + v.ky * y + v.phase;
                const slope = -v.amplitude * @sin(angle);
                return .{ .z = v.amplitude * @cos(angle), .dx = v.kx * slope, .dy = v.ky * slope };
            },
            .quadratic => |v| return .{
                .z = v.p * x + v.q * y + 0.5 * (v.a * x * x + v.d * y * y) + v.b * x * y,
                .dx = v.p + v.a * x + v.b * y,
                .dy = v.q + v.b * x + v.d * y,
            },
            .cap => |v| {
                const t = if (v.cylinder) 0 else y;
                const r2 = v.radius * v.radius - x * x - t * t;
                if (r2 <= 0) return null;
                const h = @sqrt(r2);
                return .{ .z = -h, .dx = x / h, .dy = t / h };
            },
            .ridge => |v| {
                const z = -v.amplitude * @exp(-0.5 * x * x / (v.sigma * v.sigma));
                return .{ .z = z, .dx = -x * z / (v.sigma * v.sigma), .dy = 0 };
            },
        }
    }
};

test "physical coordinates, oblique wave and camera-facing normals" {
    const t = std.testing;
    const plane = Surface{ .plane = .{ .offset = 1, .p = 2, .q = 2 } };
    const sample = plane.at(2, 3).?;
    try t.expectEqual(11, sample.z);
    try t.expectEqual([3]f64{ 2.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0 }, sample.normal());
    const grid = Grid{ .width = 256, .height = 256, .hx = 2, .hy = 0.5 };
    const wave = grid.wave(24, 18, 0.05, std.math.pi / 2.0);
    const s = wave.at(0, 0).?;
    try t.expectApproxEqAbs(-0.05 * tau * 24 / 512.0, s.dx, 1e-14);
    try t.expectApproxEqAbs(-0.05 * tau * 18 / 128.0, s.dy, 1e-14);
    try t.expectApproxEqAbs(s.z, wave.at(512, 128).?.z, 1e-13);
}

test "independent cap normals and analytic derivative checks" {
    const t = std.testing;
    const sphere = Surface{ .cap = .{ .radius = 5 } };
    try t.expect(sphere.at(5, 0) == null);
    const n = sphere.at(3, 0).?.normal();
    try t.expectApproxEqAbs(0.6, n[0], 1e-14);
    try t.expectApproxEqAbs(-0.8, n[2], 1e-14);
    for ([_]Surface{ sphere, .{ .cap = .{ .radius = 3, .cylinder = true } }, .{ .ridge = .{ .amplitude = 1, .sigma = 0.8 } }, .{ .quadratic = .{ .a = 1, .b = 0.3, .d = -2 } } }) |surface| {
        const h = 1e-5;
        const s = surface.at(1, 1).?;
        try t.expectApproxEqAbs(s.dx, (surface.at(1 + h, 1).?.z - surface.at(1 - h, 1).?.z) / (2 * h), 1e-9);
        try t.expectApproxEqAbs(s.dy, (surface.at(1, 1 + h).?.z - surface.at(1, 1 - h).?.z) / (2 * h), 1e-9);
    }
}
