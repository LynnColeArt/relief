//! Orthographic coordinates. X right, Y down, Z away from the viewer.
const std = @import("std");

pub const Camera = struct {
    pitch_x: f64,
    pitch_y: f64,

    pub fn validate(self: Camera) !void {
        for ([_]f64{ self.pitch_x, self.pitch_y }) |pitch| {
            if (!(pitch > 0 and std.math.isFinite(pitch) and std.math.isFinite(1 / pitch))) return error.InvalidPitch;
        }
    }
};

pub const Slope = struct { x: f64, y: f64 };
pub const Normal = struct {
    x: f64,
    y: f64,
    z: f64,

    /// A minimum camera-facing cosine, independent of input vector length.
    pub fn slopes(self: Normal, min_cosine: f64) !Slope {
        if (!(min_cosine >= 0 and min_cosine < 1)) return error.InvalidThreshold;
        if (!std.math.isFinite(self.x) or !std.math.isFinite(self.y) or !std.math.isFinite(self.z) or self.z >= 0) return error.InvalidNormal;
        const dx = self.x / -self.z;
        const dy = self.y / -self.z;
        if (!std.math.isFinite(dx) or !std.math.isFinite(dy) or -fromSlopes(dx, dy).z <= min_cosine) return error.GrazingNormal;
        return .{ .x = dx, .y = dy };
    }
};

/// Finite slopes. Rescale large vectors before squaring.
pub fn fromSlopes(dx: f64, dy: f64) Normal {
    const scale = 1 / @max(1, @abs(dx), @abs(dy));
    const x = dx * scale;
    const y = dy * scale;
    const z = -scale;
    const inv = 1 / @sqrt(x * x + y * y + z * z);
    return .{ .x = x * inv, .y = y * inv, .z = z * inv };
}
