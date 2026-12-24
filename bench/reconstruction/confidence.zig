//! Single-tile estimator. No access to the synthetic generator or scorer.
//! Assumes calibrated Lambertian shading and up to four periodic modes.
const std = @import("std");
const spec = @import("spectrum.zig");
const cancel = @import("cancellation.zig");
const joint = @import("joint.zig");
const fisher = @import("fisher.zig");
const Light = @import("reference/light.zig").Light;
const K = spec.Vector;
const Z = spec.Complex;
const n = spec.n;

pub const Estimate = struct {
    vector: K,
    height: Z,
    count: u8,
    confidence: f64,
    local: f64,
    sign: f64,
    gap: ?f64,
    residual: f64,
};
const Mode = struct { k: K, z: Z, power: f64 };
fn power(z: Z) f64 {
    return z.re * z.re + z.im * z.im;
}

fn candidate(s: *const spec.Spectrum, light: Light, sd: f64, primary: ?K) ?Mode {
    // The quadratures have noise SD sqrt(2)*sd/n. Exclude DC, Nyquist,
    // the opposite member of a conjugate pair and any modelled bin.
    const threshold = 50 * sd * sd / (n * n);
    var best: ?Mode = null;
    for (0..n / 2) |y| for (0..n) |x| {
        if (x == n / 2 or (y == 0 and (x == 0 or x > n / 2))) continue;
        const k = K{ .x = if (x < n / 2) @intCast(x) else @as(i32, @intCast(x)) - n, .y = @intCast(y) };
        if (primary) |p| if (p.eql(k)) continue;
        const mag = power(s.at(k));
        if (mag < threshold) continue;
        if (cancel.estimate(s, k, light)) |z| {
            const rank = if (primary == null) power(z) else mag;
            if (best == null or rank > best.?.power) best = .{ .k = k, .z = z, .power = rank };
        } else if (primary == null) {
            if (joint.nullSeed(s, k, light, sd)) |z| {
                if (best == null or power(z) > best.?.power)
                    best = .{ .k = .{ .x = @divExact(k.x, 2), .y = @divExact(k.y, 2) }, .z = z, .power = power(z) };
            }
        }
    };
    return best;
}

fn fit(comptime count: usize, modes: [count]Mode, image: *const spec.Image, light: Light, sd: f64) ?Estimate {
    var ks: [count]K = undefined;
    var seed: @Vector(2 * count, f64) = undefined;
    inline for (modes, 0..) |m, i| {
        ks[i] = m.k;
        seed[2 * i] = m.z.re;
        seed[2 * i + 1] = m.z.im;
    }
    const model = joint.Fitter(count).init(ks, light);
    var best = model.fit(image, seed);
    var gap: ?f64 = null;
    var sign: f64 = 1;
    if (cancel.transfer(ks[0], light) == 0) {
        seed[0] = -seed[0];
        seed[1] = -seed[1];
        const reverse = model.fit(image, seed);
        const d = @abs(best.sse - reverse.sse) / (sd * sd);
        if (reverse.sse < best.sse) best = reverse;
        gap = d;
        sign = 1 / (1 + @exp(-0.5 * d));
    }
    // Mixed shading can create an apparent companion. Test its fitted
    // linear contrast after nonlinear optimization, then refit the simpler
    // model when it falls below three quadrature noise standard deviations.
    if (count > 1) {
        var weakest: ?usize = null;
        var minimum = 18 * sd * sd / (n * n);
        inline for (1..count) |j| {
            const d = cancel.transfer(ks[j], light);
            const p = d * d * power(.init(best.z[2 * j], best.z[2 * j + 1]));
            if (p < minimum) {
                weakest = j;
                minimum = p;
            }
        }
        if (weakest) |skip| {
            var reduced: [count - 1]Mode = undefined;
            for (&reduced, 0..) |*mode, i| mode.* = modes[if (i < skip) i else i + 1];
            return fit(count - 1, reduced, image, light, sd);
        }
    }
    // Reject a fit whose first candidate is no longer the largest wave.
    const z = Z.init(best.z[0], best.z[1]);
    inline for (1..count) |j| {
        if (power(.init(best.z[2 * j], best.z[2 * j + 1])) > power(z)) return null;
    }
    const info = fisher.targetInformation(count, model.evaluate(best.z, image), sd) orelse return null;
    const local = 1 - @exp(-0.5 * power(z) * info / 36);
    return .{ .vector = ks[0], .height = z, .count = count, .confidence = sign * local, .sign = sign, .local = local, .gap = gap, .residual = best.sse / (sd * sd * (n * n - 2 * count)) };
}

/// The only inference boundary. Null means no viable dominant estimate.
pub fn estimate(image: *const spec.Image, light: Light, sd: f64) ?Estimate {
    if (!(sd > 0 and std.math.isFinite(sd))) return null;
    for (image) |row| for (row) |v| {
        if (!std.math.isFinite(v)) return null;
    };
    var s = spec.Spectrum.from(image);
    var modes: [4]Mode = undefined;
    const main = candidate(&s, light, sd, null) orelse return null;
    modes[0] = main;
    cancel.subtract(&s, main.k, main.z, light);
    var count: usize = 1;
    while (count < modes.len) : (count += 1) {
        const next = candidate(&s, light, sd, main.k) orelse break;
        modes[count] = next;
        s.bins[@intCast(next.k.y)][@intCast(@mod(next.k.x, n))] = .init(0, 0);
    }
    inline for (1..5) |size| if (count == size) return fit(size, modes[0..size].*, image, light, sd);
    unreachable;
}

test "constant exposure and nonfinite data provide no estimate" {
    var image: spec.Image = @splat(@splat(0.4));
    try std.testing.expect(estimate(&image, Light.tilted(90), 0.00125) == null);
    image[3][4] = std.math.nan(f64);
    try std.testing.expect(estimate(&image, Light.tilted(85), 0.00125) == null);
}
