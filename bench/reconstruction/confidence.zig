//! Single-tile estimator. No access to the synthetic generator or scorer.
//! Assumes calibrated Lambertian shading and up to four periodic modes.
const std = @import("std");
const spec = @import("spectrum.zig");
const cancel = @import("cancellation.zig");
const joint = @import("joint.zig");
const signs = @import("signs.zig");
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

fn candidate(s: *const spec.Spectrum, light: Light, sd: f64, primary: ?K, visible_only: bool) ?Mode {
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
        } else if (primary == null and !visible_only) {
            if (joint.nullSeed(s, k, light, sd)) |z| {
                if (best == null or power(z) > best.?.power)
                    best = .{ .k = .{ .x = @divExact(k.x, 2), .y = @divExact(k.y, 2) }, .z = z, .power = power(z) };
            }
        }
    };
    return best;
}

fn fit(comptime count: usize, modes: [count]Mode, audit: ?*signs.Pair, image: *const spec.Image, light: Light, sd: f64) ?Estimate {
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
        if (audit) |pair| {
            const left = signs.Branch.init(count, ks, best);
            const right = signs.Branch.init(count, ks, reverse);
            pair.* = if (reverse.sse < best.sse) .{ .best = right, .other = left } else .{ .best = left, .other = right };
        }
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
            return fit(count - 1, reduced, audit, image, light, sd);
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
    const s = spec.Spectrum.from(image);
    const main = candidate(&s, light, sd, null, false) orelse return null;
    return reconstruct(&s, main, null, image, light, sd);
}

fn reconstruct(original: *const spec.Spectrum, main: Mode, audit: ?*signs.Pair, image: *const spec.Image, light: Light, sd: f64) ?Estimate {
    var s = original.*;
    var modes: [4]Mode = undefined;
    modes[0] = main;
    cancel.subtract(&s, main.k, main.z, light);
    var count: usize = 1;
    while (count < modes.len) : (count += 1) {
        const next = candidate(&s, light, sd, main.k, true) orelse break;
        modes[count] = next;
        s.bins[@intCast(next.k.y)][@intCast(@mod(next.k.x, n))] = .init(0, 0);
    }
    inline for (1..5) |size| if (count == size) return fit(size, modes[0..size].*, audit, image, light, sd);
    unreachable;
}

test "constant exposure and nonfinite data provide no estimate" {
    var image: spec.Image = @splat(@splat(0.4));
    try std.testing.expect(estimate(&image, Light.tilted(90), 0.00125) == null);
    image[3][4] = std.math.nan(f64);
    try std.testing.expect(estimate(&image, Light.tilted(85), 0.00125) == null);
}

pub const Audit = struct {
    repeatability: f64,
    supports: u8,
    reversed: bool,
    uncapped: f64,
};
pub const Comparison = struct {
    audit: ?Audit = null,
    original: ?Estimate,
    winner: ?Estimate,
    alternatives: u8,
    weight: f64,
};

// Approximate support evidence. A complex wave costs two real parameters.
// Sum the two sign likelihoods with equal prior mass when applicable.
fn logEvidence(e: Estimate) f64 {
    const k: f64 = @floatFromInt(e.count);
    const pixels = n * n;
    const penalty = if (e.gap != null) @log(2 * e.sign) else 0;
    return -0.5 * e.residual * (pixels - 2 * k) - k * @log(@as(f64, pixels)) - penalty;
}

fn combine(original: ?Estimate, fits: []const Estimate) Comparison {
    if (fits.len == 0) return .{ .original = original, .winner = null, .alternatives = 0, .weight = 0 };
    var winner = fits[0];
    for (fits[1..]) |e| if (logEvidence(e) > logEvidence(winner)) {
        winner = e;
    };
    var total: f64 = 0;
    for (fits) |e| total += @exp(logEvidence(e) - logEvidence(winner));
    winner.confidence /= total;
    return .{ .original = original, .winner = winner, .alternatives = @intCast(fits.len - 1), .weight = 1 / total };
}

/// Compare the original dominant hypothesis with a linearly visible
/// explanation and the two strongest distinct even-harmonic explanations.
/// Each support is rebuilt from the same untouched image spectrum.
pub fn compete(image: *const spec.Image, light: Light, sd: f64) Comparison {
    return compare(image, light, sd, false);
}

/// Compare Atlas VI with signed inference on the exact same exposure.
pub fn signedComparison(image: *const spec.Image, light: Light, sd: f64) Comparison {
    return compare(image, light, sd, true);
}

fn compare(image: *const spec.Image, light: Light, sd: f64, signed: bool) Comparison {
    const empty = combine(null, &.{});
    if (!(sd > 0 and std.math.isFinite(sd))) return empty;
    for (image) |row| for (row) |v| {
        if (!std.math.isFinite(v)) return empty;
    };
    const s = spec.Spectrum.from(image);
    const main = candidate(&s, light, sd, null, false) orelse return empty;
    var list: [4]Mode = undefined;
    list[0] = main;
    var len: usize = 1;
    if (cancel.transfer(main.k, light) == 0) {
        if (candidate(&s, light, sd, null, true)) |visible| {
            list[len] = visible;
            len += 1;
        }
    }
    var nulls: [2]?Mode = .{ null, null };
    for (0..n / 4) |y| for (0..n / 2) |x| {
        if (x == n / 4 or (y == 0 and (x == 0 or x > n / 4))) continue;
        const k = K{ .x = if (x < n / 4) @intCast(x) else @as(i32, @intCast(x)) - n / 2, .y = @intCast(y) };
        const h = K{ .x = 2 * k.x, .y = 2 * k.y };
        // A proposal needs only 3 sigma. The full nonlinear fit and
        // complexity penalty decide whether it survives.
        const z = joint.nullSeed(&s, h, light, sd / 2) orelse continue;
        const m = Mode{ .k = k, .z = z, .power = power(s.at(h)) };
        if (nulls[0] == null or m.power > nulls[0].?.power) {
            nulls[1] = nulls[0];
            nulls[0] = m;
        } else if (nulls[1] == null or m.power > nulls[1].?.power) nulls[1] = m;
    };
    for (nulls) |item| if (item) |m| {
        if (m.k.eql(main.k)) continue;
        list[len] = m;
        len += 1;
    };
    var branches: [4]signs.Pair = undefined;
    var fits: [4]Estimate = undefined;
    var used: usize = 0;
    var original: ?Estimate = null;
    for (list[0..len], 0..) |m, i| {
        const e = reconstruct(&s, m, if (signed) &branches[used] else null, image, light, sd) orelse continue;
        if (i == 0) original = e;
        fits[used] = e;
        used += 1;
    }
    var result = combine(original, fits[0..used]);
    if (!signed) return result;
    result.original = result.winner;
    const e = result.winner orelse return result;
    if (e.gap == null) return result;
    for (fits[0..used], 0..) |f, i| {
        if (!f.vector.eql(e.vector)) continue;
        const d = signs.resolve(branches[i], image, light, sd) orelse {
            result.winner = null;
            return result;
        };
        const base = d.local * result.weight;
        result.audit = .{ .repeatability = d.repeatability, .supports = d.supports, .reversed = d.reversed, .uncapped = base * d.sign };
        result.winner = .{ .vector = e.vector, .height = d.height, .count = d.count, .residual = d.residual, .sign = d.sign, .local = d.local, .gap = d.gap, .confidence = base * @min(d.sign, d.repeatability) };
        return result;
    }
    unreachable;
}

test "distinct frequencies split equal evidence and extreme odds stay finite" {
    const a = Estimate{ .vector = .{ .x = 1, .y = 0 }, .height = .init(1, 0), .count = 1, .confidence = 0.96, .local = 0.96, .sign = 1, .gap = null, .residual = 1 };
    var b = a;
    b.vector.x = 2;
    const tied = combine(a, &.{ a, b });
    try std.testing.expectEqual(0.5, tied.weight);
    try std.testing.expectEqual(0.48, tied.winner.?.confidence);
    try std.testing.expectEqual(a, tied.original.?);
    b.residual = 100;
    const clear = combine(b, &.{ b, a });
    try std.testing.expectEqual(a, clear.winner.?);
    b.count = 2;
    b.residual = 1;
    try std.testing.expect(logEvidence(a) > logEvidence(b));
}

test "flat input yields no competing proposals" {
    const image: spec.Image = @splat(@splat(0.3));
    const result = compete(&image, Light.tilted(90), 0.00125);
    try std.testing.expect(result.winner == null and result.original == null);
}
