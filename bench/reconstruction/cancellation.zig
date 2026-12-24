//! A single nonlinear matching-pursuit step. Inputs are measured radiance
//! and calibration only. All frequencies use cycles per tile.
const std = @import("std");
const spec = @import("spectrum.zig");
const Light = @import("reference/light.zig").Light;
const Vector = spec.Vector;
const Complex = spec.Complex;
const Spectrum = spec.Spectrum;
const n = spec.n;
const rho = 0.6;

fn frequency(m: i32) f64 {
    return spec.omega * @as(f64, @floatFromInt(m));
}

pub const filter = blk: {
    var taps: [n]f64 = undefined;
    for (&taps, 0..) |*h, i| {
        const c = @cos(frequency(@intCast(i)) / 2);
        h.* = c * c * c * c;
    }
    break :blk taps;
};

pub fn transfer(k: Vector, light: Light) f64 {
    const x = frequency(k.x);
    const y = frequency(k.y);
    const dot = x * light.direction[0] + y * light.direction[1];
    if (@abs(dot) < 1e-12) return 0;
    const h = @cos(x / 2) * @cos(y / 2);
    return rho * dot * h * h * h * h;
}

pub fn estimate(s: *const Spectrum, k: Vector, light: Light) ?Complex {
    const d = transfer(k, light);
    if (d == 0) return null;
    const z = s.at(k);
    return .init(z.im / d, -z.re / d);
}

pub const Fit = struct {
    vectors: [2]Vector,
    coeff: [2]?Complex,
    applied: bool,
};

pub const phase = blk: {
    var unit: [n]Complex = undefined;
    for (&unit, 0..) |*p, i| {
        const angle = frequency(@intCast(i));
        p.* = .init(@cos(angle), @sin(angle));
    }
    break :blk unit;
};

// The rendered tile depends only on k·r modulo n. Transform a single
// phase cycle and scatter each harmonic to its 2D bin. Multiple harmonics
// can alias to the same bin, including the fundamental.
pub fn subtract(residual: *Spectrum, k: Vector, z: Complex, light: Light) void {
    var line: [n]Complex = undefined;
    for (&line, phase) |*p, e| {
        const slope = -(z.re * e.im + z.im * e.re);
        const v = light.intensity(.{ .z = 0, .dx = frequency(k.x) * slope, .dy = frequency(k.y) * slope }, rho);
        p.* = .init(v, 0);
    }
    spec.fft(&line);
    for (line, 0..) |c, i| {
        const m: i32 = @intCast(i);
        const x: usize = @intCast(@mod(m * k.x, n));
        const y: usize = @intCast(@mod(m * k.y, n));
        // Unnormalized 2D transform has one more factor n than the line.
        const gain = n * filter[x] * filter[y];
        residual.bins[y][x] = residual.bins[y][x].sub(.init(gain * c.re, gain * c.im));
    }
}

pub fn solve(s: *const Spectrum, light: Light) Fit {
    const peaks = s.strongest();
    const k = peaks[0];
    const fallback = Fit{ .vectors = peaks, .coeff = .{ estimate(s, k, light), estimate(s, peaks[1], light) }, .applied = false };
    var z = fallback.coeff[0] orelse return fallback;
    const norm2 = frequency(k.x) * frequency(k.x) + frequency(k.y) * frequency(k.y);
    var residual: Spectrum = undefined;
    // Invert the rendered fundamental by correcting the small-slope
    // estimate. Stay inside the unshadowed region for a 45-degree tilt.
    for (0..8) |iteration| {
        if (norm2 * (z.re * z.re + z.im * z.im) >= 1) return fallback;
        residual = s.*;
        subtract(&residual, k, z, light);
        const delta = estimate(&residual, k, light).?;
        if (delta.re * delta.re + delta.im * delta.im < 1e-20) break;
        if (iteration < 7) z = z.add(delta);
    }
    const candidates = residual.strongest();
    const second = if (candidates[0].eql(k)) candidates[1] else candidates[0];
    return .{ .vectors = .{ k, second }, .coeff = .{ z, estimate(&residual, second, light) }, .applied = true };
}

test "phase-line scatter matches a full 2D render including folded harmonics" {
    const grid = @import("reference/surface.zig").Grid{ .width = n, .height = n };
    const light = Light.tilted(30);
    const phi = 1.25;
    const a = 0.3;
    for ([_]Vector{ .{ .x = 4, .y = 0 }, .{ .x = -3, .y = 5 }, .{ .x = 8, .y = 8 } }) |k| {
        const surface = grid.wave(k.x, k.y, a, phi);
        var image: spec.Image = undefined;
        for (&image, 0..) |*row, y| for (row, 0..) |*pixel, x| {
            pixel.* = light.intensity(surface.at(@floatFromInt(x), @floatFromInt(y)).?, rho);
        };
        // The benchmark applies the binomial filter directly to image pixels.
        var filtered: spec.Image = undefined;
        const taps = [_]f64{ 1, 4, 6, 4, 1 };
        for (&filtered, 0..) |*row, y| for (row, 0..) |*v, x| {
            v.* = 0;
            for (taps, 0..) |ty, j| for (taps, 0..) |tx, i| {
                v.* += ty * tx * image[(y + n + j - 2) % n][(x + n + i - 2) % n] / 256;
            };
        };
        var residual = Spectrum.from(&filtered);
        subtract(&residual, k, .init(a * @cos(phi), a * @sin(phi)), light);
        for (residual.bins) |row| for (row) |v| {
            try std.testing.expectApproxEqAbs(0, v.re, 1e-10);
            try std.testing.expectApproxEqAbs(0, v.im, 1e-10);
        };
    }
}

test "null and excessive slope keep the two original search bins" {
    var image: spec.Image = undefined;
    for (&image) |*row| for (row, 0..) |*p, x| {
        p.* = phase[x].re + 0.1 * phase[2 * x % n].im;
    };
    const s = Spectrum.from(&image);
    for ([_]u8{ 0, 90 }) |az| {
        const fit = solve(&s, Light.tilted(az));
        try std.testing.expect(!fit.applied);
        try std.testing.expectEqualDeep(s.strongest(), fit.vectors);
    }
}
