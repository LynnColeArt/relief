const std = @import("std");
const geometry = @import("reference/surface.zig");

pub fn main() !void {
    const grid = geometry.Grid{ .width = 256, .height = 8 };
    const wave = grid.wave(32, 0, 0.05, 0);
    const sample = wave.at(2, 0).?;
    std.debug.print("Period 8 at x=2   height {d:.6}   slope {d:.6}\n", .{ sample.z, sample.dx });
}
test {
    _ = geometry;
}
