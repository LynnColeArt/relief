//! Four real parameters, two measured wave vectors, one calibrated exposure.
//! For a fundamental invisible to the linear model, seed both square roots
//! of a measured second harmonic and compare the two optimized images.
const std = @import("std");
const spec = @import("spectrum.zig");
const cancel = @import("cancellation.zig");
const Light = @import("reference/light.zig").Light;
const Vector = spec.Vector;
const Complex = spec.Complex;
const Image = spec.Image;
const n = spec.n;
const V = @Vector(4, f64);
const rho = 0.6;

pub const Fit = struct {
    vectors: [2]Vector,
    coeff: [2]?Complex,
    status: enum { fallback, refined, ambiguous, dual },
    gap: ?f64 = null,
};

fn splat(x: f64) V {
    return @splat(x);
}
fn squared(x: f64) f64 {
    return x * x;
}
fn frequency(m: i32) f64 {
    return spec.omega * @as(f64, @floatFromInt(m));
}

const Mode = struct {
    k: Vector,
    x: f64,
    y: f64,
    fn init(k: Vector) Mode {
        return .{ .k = k, .x = frequency(k.x), .y = frequency(k.y) };
    }
    fn basis(m: Mode, x: usize, y: usize) Complex {
        const i = m.k.x * @as(i32, @intCast(x)) + m.k.y * @as(i32, @intCast(y));
        const e = cancel.phase[@intCast(@mod(i, n))];
        return .init(-e.im, -e.re);
    }
};

// Differentiate the normalized diffuse response before applying the same
// linear camera operator to the intensity and each Jacobian column.
const Pixel = struct {
    value: f64,
    jac: V,
    fn filter(a: Pixel, b: Pixel, c: Pixel, d: Pixel, e: Pixel) Pixel {
        return .{
            .value = ((a.value + e.value) + 4 * (b.value + d.value) + 6 * c.value) / 16,
            .jac = ((a.jac + e.jac) + splat(4) * (b.jac + d.jac) + splat(6) * c.jac) * splat(1.0 / 16.0),
        };
    }
};
const Model = struct {
    a: Mode,
    b: Mode,
    light: Light,

    fn pixel(m: Model, z: V, x: usize, y: usize) Pixel {
        const a = m.a.basis(x, y);
        const b = m.b.basis(x, y);
        const u = a.re * z[0] + a.im * z[1];
        const v = b.re * z[2] + b.im * z[3];
        const p = m.a.x * u + m.b.x * v;
        const q = m.a.y * u + m.b.y * v;
        const l = m.light.direction;
        const t = l[0] * p + l[1] * q - l[2];
        if (t <= 0) return .{ .value = 0, .jac = splat(0) };
        const inv = 1 / (1 + p * p + q * q);
        const r = rho * @sqrt(inv);
        const dp = r * (l[0] - t * p * inv);
        const dq = r * (l[1] - t * q * inv);
        const da = dp * m.a.x + dq * m.a.y;
        const db = dp * m.b.x + dq * m.b.y;
        return .{ .value = r * t, .jac = .{ da * a.re, da * a.im, db * b.re, db * b.im } };
    }

    fn evaluate(m: Model, z: V, image: *const Image) Normal {
        var rows: [n][n]Pixel = undefined;
        for (&rows, 0..) |*row, y| {
            var src: [n]Pixel = undefined;
            for (&src, 0..) |*p, x| p.* = m.pixel(z, x, y);
            for (row, 0..) |*p, x| p.* = Pixel.filter(src[(x + n - 2) % n], src[(x + n - 1) % n], src[x], src[(x + 1) % n], src[(x + 2) % n]);
        }
        var result = Normal{};
        for (image, 0..) |row, y| for (row, 0..) |obs, x| {
            const p = Pixel.filter(rows[(y + n - 2) % n][x], rows[(y + n - 1) % n][x], rows[y][x], rows[(y + 1) % n][x], rows[(y + 2) % n][x]);
            const err = obs - p.value;
            result.sse += err * err;
            result.rhs += splat(err) * p.jac;
            inline for (0..4) |i| result.gram[i] += splat(p.jac[i]) * p.jac;
        };
        return result;
    }

    fn fit(m: Model, image: *const Image, seed: V) Solution {
        var z = seed;
        var normal = m.evaluate(z, image);
        for (0..6) |_| {
            const step = normal.solve() orelse break;
            if (@reduce(.Add, step * step) < 1e-16) break;
            const next = z + step;
            const candidate = m.evaluate(next, image);
            if (!(candidate.sse < normal.sse)) break;
            normal = candidate;
            z = next;
        }
        return .{ .z = z, .sse = normal.sse };
    }
};

const Solution = struct { z: V, sse: f64 };
const Normal = struct {
    gram: [4]V = @splat(@splat(0)),
    rhs: V = @splat(0),
    sse: f64 = 0,

    // Cholesky solve with a small relative diagonal regularizer.
    fn solve(self: Normal) ?V {
        var l: [4][4]f64 = undefined;
        var x: [4]f64 = self.rhs;
        for (0..4) |i| {
            for (0..i + 1) |j| {
                const row: [4]f64 = self.gram[i];
                var a = row[j];
                if (i == j) a += 1e-8 * row[i];
                for (0..j) |k| a -= l[i][k] * l[j][k];
                if (i == j) {
                    if (!(a > 1e-16)) return null;
                    l[i][j] = @sqrt(a);
                } else l[i][j] = a / l[j][j];
            }
            for (0..i) |j| x[i] -= l[i][j] * x[j];
            x[i] /= l[i][i];
        }
        for (0..4) |k| {
            const i = 3 - k;
            for (i + 1..4) |j| x[i] -= l[j][i] * x[j];
            x[i] /= l[i][i];
        }
        return x;
    }
};

fn coeff(z: V) [2]?Complex {
    return .{ .init(z[0], z[1]), .init(z[2], z[3]) };
}

fn nullSeed(s: *const spec.Spectrum, h: Vector, light: Light, sd: f64) ?Complex {
    if (@mod(h.x, 2) != 0 or @mod(h.y, 2) != 0 or cancel.transfer(h, light) != 0) return null;
    const v = s.at(h);
    const mag = @sqrt(squared(v.re) + squared(v.im));
    if (mag < 6 * sd * @sqrt(2.0) / n or mag == 0) return null;
    const blur = cancel.filter[@intCast(@mod(h.x, n))] * cancel.filter[@intCast(@mod(h.y, n))];
    const k2 = (squared(frequency(h.x)) + squared(frequency(h.y))) / 4;
    const amplitude = @sqrt(4 * mag / (rho * (-light.direction[2]) * blur * k2));
    if (amplitude * @sqrt(k2) >= 1) return null;
    const phase = std.math.atan2(v.im, v.re) / 2;
    return .init(amplitude * @cos(phase), amplitude * @sin(phase));
}

fn signal(s: *const spec.Spectrum, k: Vector, sd: f64) f64 {
    const z = s.at(k);
    return @sqrt((squared(z.re) + squared(z.im)) / 2) * n / sd;
}

// A mixed shading term can outrank the second fundamental. Evaluate
// neighboring sideband hypotheses using the same number of parameters.
fn fitPair(image: *const Image, s: *const spec.Spectrum, light: Light, sd: f64, k: Vector, a: Complex, peak: Vector) ?Fit {
    if (signal(s, peak, sd) < 6 or cancel.transfer(peak, light) == 0) return null;
    var best = std.math.inf(f64);
    var runner_up = std.math.inf(f64);
    var result: ?Fit = null;
    for ([_]i32{ 0, -1, 1 }) |offset| {
        var other = Vector{ .x = peak.x + offset * k.x, .y = peak.y + offset * k.y };
        if (@abs(other.x) >= n / 2 or @abs(other.y) >= n / 2) continue;
        if (other.y < 0 or (other.y == 0 and other.x < 0)) other = .{ .x = -other.x, .y = -other.y };
        if (signal(s, other, sd) < 3) continue;
        const b = cancel.estimate(s, other, light) orelse continue;
        const model = Model{ .a = Mode.init(k), .b = Mode.init(other), .light = light };
        for ([_]f64{ 1, -1 }) |sign| {
            const solution = model.fit(image, .{ sign * a.re, sign * a.im, b.re, b.im });
            if (solution.sse < best) {
                runner_up = best;
                best = solution.sse;
                result = .{ .vectors = .{ k, other }, .coeff = coeff(solution.z), .status = .dual };
            } else runner_up = @min(runner_up, solution.sse);
        }
    }
    var fit = result orelse return null;
    const other = fit.vectors[1];
    const gap = (runner_up - best) / squared(sd);
    fit.gap = gap;
    // Orthogonal gradients remove the cross term identically. The
    // likelihood gap is a decision rule, not a posterior probability.
    if (k.x * other.x + k.y * other.y == 0 or gap < 2 * @log(9.0)) {
        fit.status = .ambiguous;
        fit.coeff[0] = null;
    }
    return fit;
}

pub fn solve(image: *const Image, s: *const spec.Spectrum, light: Light, sd: f64, base: cancel.Fit) Fit {
    const fallback = Fit{ .vectors = base.vectors, .coeff = base.coeff, .status = .fallback };
    const peaks = s.strongest();
    for (peaks, 0..) |h, i| {
        const a = nullSeed(s, h, light, sd) orelse continue;
        const k = Vector{ .x = @divExact(h.x, 2), .y = @divExact(h.y, 2) };
        if (fitPair(image, s, light, sd, k, a, peaks[1 - i])) |fit| return fit;
    }
    const a = base.coeff[0] orelse return fallback;
    const b = base.coeff[1] orelse return fallback;
    const model = Model{ .a = Mode.init(base.vectors[0]), .b = Mode.init(base.vectors[1]), .light = light };
    const result = model.fit(image, .{ a.re, a.im, b.re, b.im });
    return .{ .vectors = base.vectors, .coeff = coeff(result.z), .status = .refined };
}

test "blurred image gradient agrees with centered differences" {
    const m = Model{ .a = Mode.init(.{ .x = 4, .y = 0 }), .b = Mode.init(.{ .x = -3, .y = 5 }), .light = Light.tilted(75) };
    const z = V{ 0.31, -0.17, 0.01, 0.02 };
    const image: Image = @splat(@splat(0.43));
    const normal = m.evaluate(z, &image);
    inline for (0..4) |i| {
        var delta = splat(0);
        delta[i] = 1e-6;
        const numerical = (m.evaluate(z + delta, &image).sse - m.evaluate(z - delta, &image).sse) / 2e-6;
        try std.testing.expectApproxEqAbs(numerical, -2 * normal.rhs[i], 1e-7);
    }
}
