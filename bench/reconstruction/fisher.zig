//! Noise-free, design-time diagnostics. All coefficients are Cartesian
//! Fourier heights in pixel pitches, so eigenvalues use the same units.
const std = @import("std");
const joint = @import("joint.zig");
const spec = @import("spectrum.zig");
const Light = @import("reference/light.zig").Light;

pub const phase_seed = 1729;
pub const samples = 32;
pub const Summary = struct {
    weakest: f64 = 0,
    target: f64 = 0,
    local: f64 = 0,
    distance: f64 = 0,
    forecast: f64 = 0,

    pub fn add(mean: *Summary, s: Summary) void {
        inline for (comptime std.meta.fieldNames(Summary)) |name| @field(mean, name) += @field(s, name) / samples;
    }
};

fn Matrix(comptime n: usize) type {
    return [n][n]f64;
}

// Cyclic Jacobi rotations on the symmetric Fisher matrix (at most 8x8).
fn minimum(comptime n: usize, input: Matrix(n)) f64 {
    var a = input;
    var scale: f64 = 0;
    for (0..n) |i| scale = @max(scale, a[i][i]);
    for (0..32) |_| {
        var done = true;
        for (0..n) |i| for (i + 1..n) |j| {
            const off = a[i][j];
            if (@abs(off) <= 1e-14 * scale) continue;
            done = false;
            const tau = (a[j][j] - a[i][i]) / (2 * off);
            const t = std.math.copysign(1.0 / (@abs(tau) + @sqrt(1 + tau * tau)), tau);
            const c = 1 / @sqrt(1 + t * t);
            const s = t * c;
            a[i][i] -= t * off;
            a[j][j] += t * off;
            a[i][j] = 0;
            a[j][i] = 0;
            for (0..n) |k| {
                if (k == i or k == j) continue;
                const u = a[k][i];
                const v = a[k][j];
                a[k][i] = c * u - s * v;
                a[k][j] = s * u + c * v;
                a[i][k] = a[k][i];
                a[j][k] = a[k][j];
            }
        };
        if (done) break;
    } else unreachable;
    var value = a[0][0];
    for (1..n) |i| value = @min(value, a[i][i]);
    return @max(0, value);
}

// Eliminate trailing coordinates by Schur complements, without the
// optimizer's damping. With keep=2 this profiles out the companions.
// With keep=0 the remainder is the squared residual outside span(J).
fn project(comptime n: usize, comptime keep: usize, input: Matrix(n), rhs: [n]f64, sse: f64) ?struct { matrix: Matrix(n), residual: f64 } {
    var a = input;
    var b = rhs;
    var residual = sse;
    var scale: f64 = 0;
    for (0..n) |i| scale = @max(scale, a[i][i]);
    for (0..n - keep) |step| {
        const j = n - 1 - step;
        const pivot = a[j][j];
        if (!(pivot > 1e-12 * scale)) return null;
        residual -= b[j] * b[j] / pivot;
        for (0..j) |i| {
            const ratio = a[i][j] / pivot;
            b[i] -= ratio * b[j];
            for (0..j) |k| a[i][k] -= ratio * a[j][k];
        }
    }
    return .{ .matrix = a, .residual = @max(0, residual) };
}

pub fn cdf(x: f64) f64 {
    if (x >= 9) return 1;
    if (x <= -9) return 0;
    // Composite Simpson integration of the standard normal density.
    const h = x / 128;
    var sum: f64 = 1 + @exp(-0.5 * x * x);
    for (1..128) |i| {
        const t = h * @as(f64, @floatFromInt(i));
        sum += (if (i % 2 == 0) @as(f64, 2) else 4) * @exp(-0.5 * t * t);
    }
    return std.math.clamp(0.5 + h * sum / (3 * @sqrt(2 * std.math.pi)), 0, 1);
}

fn signChance(d: f64) f64 {
    if (d <= 1e-8) return 0;
    return cdf(d / 2 - @log(9.0) / d);
}

fn gram(comptime n: usize, normal: anytype) Matrix(n) {
    var g: Matrix(n) = undefined;
    for (&g, normal.gram) |*row, v| row.* = v;
    return g;
}

/// Weakest local target direction after profiling out companion heights.
/// A singular block supplies no usable confidence.
pub fn targetInformation(comptime count: usize, normal: anytype, sd: f64) ?f64 {
    const n = 2 * count;
    const reduced = project(n, 2, gram(n, normal), @splat(0), 0) orelse return null;
    const a = reduced.matrix;
    return minimum(2, .{ .{ a[0][0], a[0][1] }, .{ a[1][0], a[1][1] } }) / (sd * sd);
}

/// Whitened distance to the alternative after linearized nuisance refitting.
pub fn projectedDistance(comptime count: usize, normal: anytype, sd: f64) ?f64 {
    const n = 2 * count;
    const profiled = project(n, 0, gram(n, normal), normal.rhs, normal.sse) orelse return null;
    return @sqrt(profiled.residual) / sd;
}

pub fn analyze(comptime count: usize, ks: [count]spec.Vector, phases: [count]f64, target_height: f64, h: f64, light: Light, sd: f64, clean: *const spec.Image) Summary {
    const n = 2 * count;
    const model = joint.Fitter(count).init(ks, light);
    var z: @Vector(n, f64) = undefined;
    inline for (phases, 0..) |phi, i| {
        const amp = if (i == 0) target_height else h;
        z[2 * i] = amp * @cos(phi);
        z[2 * i + 1] = amp * @sin(phi);
    }
    const normal = model.evaluate(z, clean);
    const g = gram(n, normal);
    const effective = targetInformation(count, normal, sd) orelse @panic("rank-deficient nuisance block");
    // A ball of radius 20% of the true amplitude lies inside both hit
    // tolerances. Conservative probability under a local Gaussian model.
    const radius = 0.2 * target_height;
    const local = 1 - @exp(-0.5 * radius * radius * effective);
    var out = Summary{ .weakest = minimum(n, g) / (sd * sd), .target = effective, .local = local, .forecast = local };
    if (light.direction[0] == 0) {
        z[0] = -z[0];
        z[1] = -z[1];
        const flipped = model.evaluate(z, clean);
        out.distance = projectedDistance(count, flipped, sd) orelse @panic("rank-deficient alternate fit");
        out.forecast = local * signChance(out.distance);
    }
    return out;
}

test "rotated spectrum, nuisance elimination and orthogonal projection" {
    const t = std.testing;
    const a = Matrix(3){ .{ 5, 0, 3 }, .{ 0, 4, 0 }, .{ 3, 0, 5 } };
    try t.expectApproxEqAbs(2, minimum(3, a), 1e-12);
    try t.expectApproxEqAbs(3.2, project(3, 2, a, @splat(0), 0).?.matrix[0][0], 1e-12);
    try t.expectApproxEqAbs(1, project(3, 0, a, .{ 5, 0, 3 }, 6).?.residual, 1e-12);
    try t.expect(project(2, 0, .{ .{ 1, 1 }, .{ 1, 1 } }, @splat(0), 0) == null);
    try t.expectApproxEqAbs(0.975, cdf(1.95996398454), 1e-8);
    try t.expectEqual(0, signChance(0));
    try t.expectApproxEqAbs(0.5, signChance(@sqrt(2 * @log(9.0))), 1e-10);
}
