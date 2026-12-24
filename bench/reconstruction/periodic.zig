//! Shared periodic reference camera and signed recovery rule.
const std = @import("std");
const geo = @import("reference/surface.zig");
const spec = @import("spectrum.zig");
const n = spec.n;
const Image = spec.Image;
const Complex = spec.Complex;
pub fn wave(k: spec.Vector, amplitude: f64, phase: f64) geo.Surface {
    return (geo.Grid{ .width = n, .height = n }).wave(k.x, k.y, amplitude, phase);
}

// Centered binomial blur, implemented in the spatial domain independently
// of the inverse transfer function. Both dimensions wrap at the tile edges.
pub fn blur(image: *Image) void {
    var tmp: Image = undefined;
    for (0..2) |_| {
        for (image, &tmp) |src, *dest| for (dest, 0..) |*v, x| {
            v.* = 0.25 * (src[(x + n - 1) % n] + 2 * src[x] + src[(x + 1) % n]);
        };
        for (image, 0..) |*row, y| for (row, 0..) |*v, x| {
            v.* = 0.25 * (tmp[(y + n - 1) % n][x] + 2 * tmp[y][x] + tmp[(y + 1) % n][x]);
        };
    }
}

pub fn hit(z: ?Complex, height: f64, phase: f64) bool {
    const v = z orelse return false;
    const gain = @sqrt(v.re * v.re + v.im * v.im) / height;
    // Dot product with the true unit phasor tests wrapped phase directly.
    return gain >= 0.8 and gain <= 1.2 and v.re * @cos(phase) + v.im * @sin(phase) >= gain * height * @cos(std.math.pi / 12.0);
}
