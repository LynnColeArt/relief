const std = @import("std");
const Sample = @import("surface.zig").Sample;

pub const Light = struct {
    direction: [3]f64,
    ambient: f64 = 0,
    power: f64 = 1,

    /// Tilt 45 degrees. Preserve an exact null along x at a right angle.
    pub fn tilted(azimuth: u8) Light {
        const r = @as(f64, @floatFromInt(azimuth)) * std.math.pi / 180;
        const k = @sqrt(0.5);
        return .{ .direction = .{ if (azimuth == 90) 0 else k * @cos(r), k * @sin(r), -k } };
    }

    pub fn intensity(self: Light, s: Sample, albedo: f64) f64 {
        const n = s.normal();
        const l = self.direction;
        return albedo * (self.ambient + self.power * @max(0, n[0] * l[0] + n[1] * l[1] + n[2] * l[2]));
    }

    /// Independently shade a flat sheet with the matching spatial reflectance.
    pub fn verifyTwin(self: Light, radiance: f64) !void {
        const flat = Sample{ .z = 0, .dx = 0, .dy = 0 };
        const white = self.intensity(flat, 1);
        if (!(white > 0)) return error.UnlitSheet;
        const paint = radiance / white;
        if (!(paint >= 0 and paint <= 1)) return error.ImpossiblePaint;
        if (@abs(self.intensity(flat, paint) - radiance) > 1e-12) return error.TwinMismatch;
    }
};

test "reject infeasible paint rather than clipping it" {
    try std.testing.expectError(error.ImpossiblePaint, Light.tilted(0).verifyTwin(1));
}
