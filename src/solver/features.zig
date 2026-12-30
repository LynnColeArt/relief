//! Optional image-space anatomical relief, controlled by explicit landmarks.
const std = @import("std");
const disjoint = @import("../plane.zig").disjoint;
pub const Feature = struct {
    x: f32,
    y: f32,
    sigma_x: f32,
    sigma_y: f32,
    /// Positive projection moves toward the viewer.
    projection: f32,
};
pub fn solve(w: usize, h: usize, prior: []const f32, mask: []const f32, features: []const Feature, out: []f32) !void {
    const n = try std.math.mul(usize, w, h);
    if (n == 0 or prior.len != n or mask.len != n or out.len != n) return error.InvalidShape;
    inline for (.{ prior, mask, features }) |src| try disjoint(src, out);
    for (features) |p| {
        if (!(p.sigma_x >= 1 and p.sigma_y >= 1 and @abs(p.projection) <= 1)) return error.InvalidParameter;
        inline for (.{ p.x, p.y, p.sigma_x, p.sigma_y }) |x| if (!std.math.isFinite(x)) return error.InvalidParameter;
    }
    for (prior, mask, out, 0..) |z, m, *dst, i| {
        if (!(z >= 0 and z <= 1 and m >= 0 and m <= 1)) return error.InvalidParameter;
        var dz: f32 = 0;
        if (m > 0) for (features) |p| {
            const x = (@as(f32, @floatFromInt(i % w)) - p.x) / p.sigma_x;
            const y = (@as(f32, @floatFromInt(i / w)) - p.y) / p.sigma_y;
            dz += p.projection * @exp(-0.5 * (x * x + y * y));
        };
        dst.* = std.math.clamp(z - m * dz, 0, 1);
    }
}

test "opposite projections preserve soft masks" {
    const z: [9]f32 = @splat(0.5);
    var out: [9]f32 = undefined;
    try solve(3, 3, &z, &.{ 0, 0, 0, 1, 0.5, 1, 0, 0, 0 }, &.{
        .{ .x = 0, .y = 1, .sigma_x = 1, .sigma_y = 1, .projection = 0.1 },
        .{ .x = 2, .y = 1, .sigma_x = 1, .sigma_y = 1, .projection = -0.1 },
    }, &out);
    try std.testing.expect(out[3] < 0.42 and out[5] > 0.58 and out[4] == 0.5 and out[0] == 0.5);
}
