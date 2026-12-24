//! Reference capture for x-periodic surfaces extruded along y.
const std = @import("std");
const geo = @import("surface.zig");
const Light = @import("light.zig").Light;

pub const width = 256;
pub const Row = [width]f64;
pub const albedo = 0.6;

pub const Profile = struct {
    height: Row,
    slope: Row,
    exposure: Row,
};

pub fn periodicBlur(row: Row) Row {
    var out: Row = undefined;
    // Two applications of a centered [1,2,1]/4 filter.
    var input = row;
    for (0..2) |_| {
        for (&out, 0..) |*p, i| p.* = (input[(i + width - 1) % width] + 2 * input[i] + input[(i + 1) % width]) * 0.25;
        input = out;
    }
    return out;
}

pub fn ideal(cycles: u8, amplitude: f64, phase: f64, light: Light) !Profile {
    const surface = (geo.Grid{ .width = width, .height = 8 }).wave(cycles, 0, amplitude, phase);
    var profile: Profile = undefined;
    for (0..width) |i| {
        const s = surface.at(@floatFromInt(i), 0).?;
        profile.height[i] = s.z;
        profile.slope[i] = s.dx;
        const radiance = light.intensity(s, albedo);
        try light.verifyTwin(radiance);
        if (light.direction[0] == 0) {
            const opposite = geo.Sample{ .z = -s.z, .dx = -s.dx, .dy = 0 };
            if (light.intensity(opposite, albedo) != radiance) return error.SignMismatch;
        }
        profile.exposure[i] = radiance;
    }
    return profile;
}

test "periodic sensor preserves constants and has the correct impulse response" {
    const t = std.testing;
    const uniform: Row = @splat(0.75);
    try t.expectEqual(uniform, periodicBlur(uniform));
    var impulse: Row = @splat(0);
    impulse[0] = 1;
    const result = periodicBlur(impulse);
    try t.expectEqual(0.375, result[0]);
    try t.expectEqual(0.25, result[255]);
    try t.expectEqual(0.0625, result[2]);
}

test "opposite profiles under frontal light give identical radiance" {
    const light = Light{ .direction = .{ 0, 0, -1 } };
    const a = try ideal(32, 0.05, 0.36, light);
    const b = try ideal(32, -0.05, 0.36, light);
    try std.testing.expectEqual(a.exposure, b.exposure);
}

const noise = @import("noise.zig");
pub const Sensor = enum { legacy, integrated, noisy };

/// Pixel aperture convolved with a normalized, truncated Gaussian on the
/// fine grid. Extrusion makes the y kernel integrate to exactly one.
pub fn integrated(comptime s: usize, surface: geo.Surface, light: Light, sigma: f64) !Row {
    if (!(sigma >= 0 and sigma <= 1)) return error.InvalidBlur;
    const radius: usize = @intFromFloat(@ceil(4 * sigma * s));
    var kernel: [9 * s]f64 = @splat(0);
    var mass: f64 = 0;
    for (0..2 * radius + 1) |k| {
        const x = (@as(f64, @floatFromInt(k)) - @as(f64, @floatFromInt(radius))) / s;
        const weight = if (radius == 0) 1 else @exp(-0.5 * x * x / (sigma * sigma));
        for (0..s) |j| kernel[k + j] += weight;
        mass += weight * s;
    }
    var fine: [width * s]f64 = undefined;
    for (&fine, 0..) |*f, i| {
        const x = (@as(f64, @floatFromInt(i)) + 0.5) / s - 0.5;
        const sample = surface.at(x, 0) orelse return error.MissingSupport;
        f.* = light.intensity(sample, albedo);
        try light.verifyTwin(f.*);
    }
    var result: Row = undefined;
    for (&result, 0..) |*v, i| {
        var sum: f64 = 0;
        for (kernel[0 .. s + 2 * radius], 0..) |w, j| sum += w * fine[(i * s + fine.len - radius + j) % fine.len];
        v.* = sum / mass;
    }
    return result;
}

pub fn capture(surface: geo.Surface, light: Light, profile: *const Profile, sensor: Sensor, read_key: u64, frame: []f64) !void {
    const rows: usize = if (sensor == .legacy) 8 else 256;
    if (frame.len != width * rows) return error.WrongLength;
    const expected = switch (sensor) {
        .legacy => periodicBlur(profile.exposure),
        .integrated => try integrated(32, surface, light, 0),
        .noisy => try integrated(32, surface, light, 0.8),
    };
    for (0..rows) |y| {
        const row = frame[y * width ..][0..width];
        row.* = expected;
        if (sensor == .noisy) {
            for (0..width / 2) |pair| {
                const g = noise.normalPair(read_key, y * (width / 2) + pair);
                row[2 * pair] += 0.005 * g[0];
                row[2 * pair + 1] += 0.005 * g[1];
            }
        }
    }
}

test "constant preservation and fine-grid convergence at the shortest period" {
    const t = std.testing;
    const light = Light.tilted(0);
    const plane = try integrated(32, .{ .plane = .{} }, light, 0.8);
    for (plane) |v| try t.expectApproxEqAbs(albedo * @sqrt(0.5), v, 1e-12);
    const grid = geo.Grid{ .width = 256, .height = 256 };
    const wave = grid.wave(85, 0, 0.05, 0.31);
    for ([_]f64{ 0, 0.8 }) |sigma| {
        const coarse = try integrated(16, wave, light, sigma);
        const fine = try integrated(32, wave, light, sigma);
        var delta: f64 = 0;
        for (coarse, fine, 0..) |c, f, i| delta += (f - c) * @sin(wave.wave.kx * @as(f64, @floatFromInt(i)) + 0.31);
        try t.expect(@abs(delta / 128) < 0.001 * albedo * light.direction[0] * wave.wave.kx * 0.05);
    }
}
