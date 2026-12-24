const std = @import("std");
const controls = @import("controls.zig");

pub fn main() !void {
    const results = try controls.regression();
    for (results) |r| std.debug.print("period {d} azimuth {d} amplitude {?d:.6}\n", .{ r.period, r.azimuth, r.amplitude });
}

test {
    _ = controls;
    _ = @import("reference/noise.zig");
    _ = @import("score/profile.zig");
}
