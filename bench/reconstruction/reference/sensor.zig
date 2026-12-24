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
