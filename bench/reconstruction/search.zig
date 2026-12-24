//! One-mode baseline. Only the observed pixels enter the frequency search.
//! The horizontal direction, integer periodicity and 256-column grid are priors.
const std = @import("std");
const width = 256;
const Table = struct {
    cos: [width]f64,
    sin: [width]f64,

    fn init() Table {
        @setEvalBranchQuota(5000);
        var table: Table = undefined;
        for (0..width) |i| {
            const angle = 2 * std.math.pi * @as(f64, @floatFromInt(i)) / width;
            table.cos[i] = @cos(angle);
            table.sin[i] = @sin(angle);
        }
        return table;
    }
};
const roots = Table.init();

pub fn dominant(pixels: []const f64) ?u8 {
    std.debug.assert(pixels.len > 0 and pixels.len % width == 0);
    var row: [width]f64 = @splat(0);
    for (pixels, 0..) |v, i| row[i % width] += v;
    // Subtract an anchor first so a constant signal cancels exactly.
    const anchor = row[0];
    for (&row) |*v| v.* -= anchor;
    var mean: f64 = 0;
    for (row) |v| mean += v / width;
    for (&row) |*v| v.* -= mean;

    var best: ?u8 = null;
    var power: f64 = 0;
    for (1..width / 2) |k| {
        var c: f64 = 0;
        var s: f64 = 0;
        for (row, 0..) |v, x| {
            const i = k * x % width;
            c += roots.cos[i] * v;
            s += roots.sin[i] * v;
        }
        const p = c * c + s * s;
        if (p > power) {
            best = @intCast(k);
            power = p;
        }
    }
    return best;
}

test "search includes frequencies absent from benchmark and excludes flat signals" {
    var line: [width]f64 = @splat(0.6);
    try std.testing.expect(dominant(&line) == null);
    for (1..128) |k| {
        for (&line, 0..) |*v, x| v.* = 0.6 + 0.01 * roots.sin[k * x % width];
        try std.testing.expectEqual(@as(u8, @intCast(k)), dominant(&line).?);
    }
}
