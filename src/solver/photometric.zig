//! Joint log-Lambertian and depth fitting for quadratic distance surfaces.
//! The constant log reflectance of each original region is eliminated
//! before merging. All moment matrices store their lower triangle.
const std = @import("std");
const Vec = [6]f64;
const Matrix = [6]Vec;
const zero: Vec = @splat(0);
const empty: Matrix = @splat(zero);

pub const Options = struct {
    /// Zero preserves the geometric solver exactly.
    strength: f64 = 0,
    /// Light azimuth clockwise from image right. Null estimates an axis
    /// and compares both opposite light directions.
    azimuth: ?f64 = null,
    /// Tangent of slant from the viewing axis.
    slant: f64 = 1,
};

pub const Light = struct { x: f64, y: f64, sx: f64 = 1, sy: f64 = 1 };

pub const Axis = struct {
    xx: f64 = 0,
    xy: f64 = 0,
    yy: f64 = 0,
    pub fn direction(self: Axis, opt: Options, w: usize, h: usize) Light {
        const angle = opt.azimuth orelse blk: {
            const phi = 0.5 * std.math.atan2(2 * self.xy, self.xx - self.yy);
            break :blk if (@cos(phi) + @sin(phi) > 0) phi + std.math.pi else phi;
        };
        // Depth and the longer image axis span the same physical range.
        const side: f64 = @floatFromInt(@max(w, h) - 1);
        return .{ .x = opt.slant * @cos(angle), .y = opt.slant * @sin(angle), .sx = side / @as(f64, @floatFromInt(w - 1)), .sy = side / @as(f64, @floatFromInt(h - 1)) };
    }
};

pub const Moments = struct {
    g: Matrix = empty,
    b: Vec = zero,
    yy: f64 = 0,
    linear: [4]f64 = @splat(0),
    chroma: [3]f64 = @splat(0),

    pub fn add(self: *Moments, v: Vec, p: [3]f32) void {
        if (@max(p[0], p[1], p[2]) >= 0.995) return;
        const y = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        if (y < 0.005) return;
        self.linear[0] += y;
        self.linear[1] += v[1] * y;
        self.linear[2] += v[2] * y;
        self.linear[3] += @as(f64, y) * y;
        const log: f64 = @log(y);
        const sum = p[0] + p[1] + p[2];
        const r: f64 = p[0] / sum;
        const b: f64 = p[2] / sum;
        self.chroma[0] += r;
        self.chroma[1] += b;
        self.chroma[2] += r * r + b * b;
        self.yy += log * log;
        for (v, 0..) |x, i| {
            self.b[i] += x * log;
            for (0..i + 1) |j| self.g[i][j] += x * v[j];
        }
    }

    pub fn center(self: *Moments, axis: *Axis) void {
        const n = self.g[0][0];
        if (n < 24) {
            self.* = .{};
            return;
        }
        const c = self.chroma;
        const variance = (c[2] - (c[0] * c[0] + c[1] * c[1]) / n) / n;
        self.yy = @max(0, self.yy - self.b[0] * self.b[0] / n);
        for (1..6) |i| {
            self.b[i] -= self.g[i][0] * self.b[0] / n;
            for (1..i + 1) |j| self.g[i][j] -= self.g[i][0] * self.g[j][0] / n;
        }
        const xx = self.g[1][1];
        const xy = self.g[2][1];
        const yy = self.g[2][2];
        const det = xx * yy - xy * xy;
        if (variance > 0.0025 or self.yy < 0.0001 * n or det <= 1e-10) {
            self.* = .{};
            return;
        }
        // An affine paint ramp can explain a signal down to the
        // assumed linear sensor noise floor without any curvature.
        const a = self.linear;
        const rx = a[1] - self.g[1][0] * a[0] / n;
        const ry = a[2] - self.g[2][0] * a[0] / n;
        const residual = a[3] - a[0] * a[0] / n - (yy * rx * rx + xx * ry * ry - 2 * xy * rx * ry) / det;
        if (residual < 0.003 * 0.003 * n) {
            self.* = .{};
            return;
        }
        const dx = (self.b[1] * yy - self.b[2] * xy) / det;
        const dy = (self.b[2] * xx - self.b[1] * xy) / det;
        const explained = (dx * self.b[1] + dy * self.b[2]) / self.yy;
        // Discount texture, chromatic changes and harsh shadow transitions.
        if (explained < 0.55 or self.yy > 0.16 * n) {
            self.* = .{};
            return;
        }
        const quality = explained * explained / (1 + variance * 200);
        const vote = quality * n / (1 + dx * dx + dy * dy);
        axis.xx += vote * dx * dx;
        axis.xy += vote * dx * dy;
        axis.yy += vote * dy * dy;
        self.yy *= quality;
        for (1..6) |i| {
            self.b[i] *= quality;
            for (1..i + 1) |j| self.g[i][j] *= quality;
        }
    }

    pub fn join(a: *const Moments, b: *const Moments) Moments {
        var m = Moments{ .yy = a.yy + b.yy };
        for (1..6) |i| {
            m.b[i] = a.b[i] + b.b[i];
            for (1..i + 1) |j| m.g[i][j] = a.g[i][j] + b.g[i][j];
        }
        return m;
    }
};

// Products of two affine polynomials in the image coordinates.
fn product(a: Vec, b: Vec) Vec {
    return .{ a[0] * b[0], a[1] * b[0] + a[0] * b[1], a[2] * b[0] + a[0] * b[2], a[1] * b[1], a[1] * b[2] + a[2] * b[1], a[2] * b[2] };
}
fn dot(a: Vec, b: Vec) f64 {
    var s: f64 = 0;
    for (a, b) |x, y| s += x * y;
    return s;
}
fn multiply(g: *const Matrix, x: Vec) Vec {
    var y: Vec = zero;
    for (0..6) |i| for (0..6) |j| {
        y[i] += g[@max(i, j)][@min(i, j)] * x[j];
    };
    return y;
}

const Prediction = struct { value: Vec, derivative: Matrix };
// Taylor expansion about a front-facing normal, through second order
// in slope. The constant term disappears with the reflectance offset.
fn predict(a: Vec, l: Light) Prediction {
    const p: Vec = .{ l.sx * a[1], 2 * l.sx * a[3], l.sx * a[4], 0, 0, 0 };
    const q: Vec = .{ l.sy * a[2], l.sy * a[4], 2 * l.sy * a[5], 0, 0, 0 };
    var t: Vec = zero;
    for (0..3) |i| t[i] = l.x * p[i] + l.y * q[i];
    const tt = product(t, t);
    const pp = product(p, p);
    const qq = product(q, q);
    var value: Vec = zero;
    var dx: Vec = zero;
    var dy: Vec = zero;
    for (0..6) |i| {
        value[i] = t[i] - 0.5 * (tt[i] + pp[i] + qq[i]);
        const one: f64 = if (i == 0) 1 else 0;
        dx[i] = l.sx * (l.x * (one - t[i]) - p[i]);
        dy[i] = l.sy * (l.y * (one - t[i]) - q[i]);
    }
    var j: Matrix = empty;
    j[1] = dx;
    j[2] = dy;
    j[3] = product(dx, .{ 0, 2, 0, 0, 0, 0 });
    const px = product(dx, .{ 0, 0, 1, 0, 0, 0 });
    const qy = product(dy, .{ 0, 1, 0, 0, 0, 0 });
    for (0..6) |i| j[4][i] = px[i] + qy[i];
    j[5] = product(dy, .{ 0, 0, 2, 0, 0, 0 });
    value[0] = 0;
    for (&j) |*v| v[0] = 0;
    return .{ .value = value, .derivative = j };
}

pub const Fit = struct { params: Vec, cost: f64 };
fn loss(depth: anytype, m: *const Moments, x: Vec, light: Light, strength: f64) f64 {
    const z = multiply(&depth.gram, x);
    const y = predict(x, light).value;
    const shape = depth.zz + dot(x, z) - 2 * dot(x, depth.rhs) + ridge(x);
    // Subtract the constant-light residual common to every tree cut.
    return shape + strength * (dot(y, multiply(&m.g, y)) - 2 * dot(y, m.b));
}
fn ridge(x: Vec) f64 {
    var s: f64 = 0;
    for (x, regularizer) |v, r| s += v * v * r;
    return s;
}
pub const regularizer: Vec = .{ 0, 0.05, 0.05, 0.2, 0.2, 0.2 };

fn step(g: *Matrix, b: *Vec) void {
    for (0..6) |i| {
        for (0..i + 1) |j| {
            var v = g[i][j];
            for (0..j) |k| v -= g[i][k] * g[j][k];
            g[i][j] = if (i == j) @sqrt(@max(1e-10, v)) else v / g[j][j];
        }
        for (0..i) |j| b[i] -= g[i][j] * b[j];
        b[i] /= g[i][i];
    }
    var i: usize = 6;
    while (i > 0) {
        i -= 1;
        for (i + 1..6) |k| b[i] -= g[k][i] * b[k];
        b[i] /= g[i][i];
    }
}

/// Small damped Gauss-Newton solve on sufficient statistics. Only quadratic
/// candidates have nonconstant normals under orthographic projection.
pub fn refine(depth: anytype, m: *const Moments, initial: Vec, light: Light, strength: f64) Fit {
    var fit = Fit{ .params = initial, .cost = loss(depth, m, initial, light, strength) };
    for (0..6) |_| {
        const x = fit.params;
        const pred = predict(x, light);
        var g = depth.gram;
        var b = multiply(&g, x);
        var err = multiply(&m.g, pred.value);
        for (0..6) |i| err[i] = m.b[i] - err[i];
        for (0..6) |i| {
            const gi = multiply(&m.g, pred.derivative[i]);
            b[i] = depth.rhs[i] - b[i] - regularizer[i] * x[i] + strength * dot(pred.derivative[i], err);
            for (0..i + 1) |j| g[i][j] += strength * dot(gi, pred.derivative[j]);
            g[i][i] += regularizer[i] + 0.001;
        }
        step(&g, &b);
        var factor: f64 = 1;
        for (0..5) |_| {
            var trial = x;
            for (0..6) |j| trial[j] += factor * b[j];
            const cost = loss(depth, m, trial, light, strength);
            if (cost < fit.cost) {
                fit = .{ .params = trial, .cost = cost };
                break;
            }
            factor *= 0.5;
        } else break;
        if (factor * factor * dot(b, b) < 1e-12) break;
    }
    return fit;
}

test "analytic shading Jacobian matches central differences on a rectangular crop" {
    const x: Vec = .{ 0.5, 0.13, -0.08, 0.04, -0.015, 0.07 };
    const light = Light{ .x = 0.53, .y = -0.63, .sx = 1.6 };
    const jac = predict(x, light).derivative;
    for (0..6) |i| {
        var hi = x;
        var lo = x;
        hi[i] += 1e-6;
        lo[i] -= 1e-6;
        for (predict(hi, light).value, predict(lo, light).value, jac[i]) |a, b, expected| {
            try std.testing.expectApproxEqAbs(expected, (a - b) / 2e-6, 1e-8);
        }
    }
}

test "an affine albedo ramp has no photometric vote" {
    var m = Moments{};
    var axis = Axis{};
    for (0..32) |j| {
        for (0..32) |i| {
            const x = @as(f64, @floatFromInt(i)) / 16 - 1;
            const y = @as(f64, @floatFromInt(j)) / 16 - 1;
            m.add(.{ 1, x, y, x * x, x * y, y * y }, @splat(@floatCast(0.45 + 0.25 * x - 0.1 * y)));
        }
    }
    m.center(&axis);
    try std.testing.expectEqual(0, m.yy);
    try std.testing.expectEqual(0, axis.xx + axis.yy);
}
