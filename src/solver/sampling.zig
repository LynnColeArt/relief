//! Sparse depth designs on full rectangular periodic grids. x is the
//! transverse axis, y the projected light direction. Transpose for x lighting.
const std = @import("std");
const g = @import("../geometry.zig");
const tau = 2 * std.math.pi;

fn float(x: usize) f64 {
    return @floatFromInt(x);
}
fn fraction(a: usize, b: usize, n: usize) usize {
    return @intCast((@as(u128, a) * b) / n);
}

/// One sample in each equal-width transverse stratum. The row winds
/// 'step' times across the torus. A half-count step on even counts
/// alternates between two rows. Return packed raster indices.
pub fn latticeInto(width: usize, height: usize, step: usize, sites: []usize) !void {
    const n = sites.len;
    if (n == 0 or n > width or height == 0) return error.InvalidLayout;
    _ = try std.math.mul(usize, width, height);
    for (sites, 0..) |*site, i| {
        const j: usize = @intCast((@as(u128, i) * step) % n);
        site.* = fraction(j, height, n) * width + fraction(i, width, n);
    }
}

pub const Mode = struct {
    cycles: usize,
    radians_per_pixel: f64,
    phase: f64,
    amplitude: f64,
    sites: [2]usize,
    pub fn height(m: Mode, column: usize) f64 {
        return m.amplitude * @cos(m.radians_per_pixel * float(column) + m.phase);
    }
    /// Subtract the provisional image-derived heights at the selected
    /// sites. The unknown common offset cancels. Reject a weak contrast.
    pub fn orientation(_: Mode, measured: [2]f64, prior: [2]f64, deadband: f64) !?f64 {
        const v = (measured[0] - prior[0]) - (measured[1] - prior[1]);
        if (!std.math.isFinite(v) or !(deadband >= 0 and std.math.isFinite(deadband))) return error.InvalidContrast;
        if (@abs(v) <= deadband) return null;
        return if (v > 0) @as(f64, 1) else -1;
    }
};

/// Conditional hypothesis for a dominant transverse sinusoid. The
/// nonconstant peak in column-mean radiance is interpreted as a second
/// harmonic. Never use this spectral heuristic as proof of geometry.
/// 'flat' is diffuse radiance on a flat sheet, excluding ambient.
pub fn detect(image: g.Height, pitch_x: f64, flat: f64, means: []f64) !?Mode {
    try image.validate();
    const w = image.width;
    if (w < 4 or image.height < 2 or means.len != w) return error.InvalidLayout;
    if (!(flat > 0 and std.math.isFinite(flat) and pitch_x > 0 and std.math.isFinite(pitch_x))) return error.InvalidCalibration;
    try @import("../plane.zig").disjoint(image.data, means);
    @memset(means, 0);
    for (0..image.height) |y| for (image.row(y), means) |v, *s| {
        if (!std.math.isFinite(v)) return error.NonFinite;
        s.* += v / float(image.height);
    };
    var peak: f64 = 0;
    var bin: usize = 0;
    var phase: f64 = 0;
    for (1..w / 2 + 1) |j| {
        var re: f64 = 0;
        var im: f64 = 0;
        for (means, 0..) |v, x| {
            const a = tau * float(j) * float(x) / float(w);
            re += v * @cos(a);
            im -= v * @sin(a);
        }
        const mag = @sqrt(re * re + im * im) / float(w);
        if (!std.math.isFinite(mag)) return error.NonFinite;
        if (mag > peak) {
            peak = mag;
            bin = j;
            phase = std.math.atan2(im, re) / 2;
        }
    }
    if (bin % 2 != 0 or peak < 1e-10 or 2 * bin == w) return null;
    const k = std.math.pi * float(bin) / float(w);
    var mode = Mode{ .cycles = bin / 2, .radians_per_pixel = k, .phase = phase, .amplitude = pitch_x * @sqrt(8 * peak / flat) / k, .sites = undefined };
    if (!std.math.isFinite(mode.amplitude)) return error.NonFinite;
    var hi: usize = 0;
    var lo: usize = 0;
    for (1..w) |x| {
        const h = mode.height(x);
        if (h > mode.height(hi) + 1e-10) hi = x;
        if (h < mode.height(lo) - 1e-10) lo = x;
    }
    if (hi == lo) return null;
    mode.sites = .{ hi, (image.height / 2) * w + lo };
    return mode;
}

test "rank-one sites are distinct and half turns alternate" {
    const t = std.testing;
    var slots: [32]usize = undefined;
    for (1..33) |n| for (0..n + 1) |step| {
        try latticeInto(32, 32, step, slots[0..n]);
        for (slots[0..n], 0..) |v, i| {
            try t.expect(v < 1024);
            if (i > 0) try t.expect(v % 32 > slots[i - 1] % 32);
        }
    };
    try latticeInto(32, 32, 6, slots[0..12]);
    try t.expectEqualSlices(usize, &.{ 0, 514, 5, 520, 10, 525, 16, 530, 21, 536, 26, 541 }, slots[0..12]);
    try t.expectError(error.InvalidLayout, latticeInto(31, 32, 1, &slots));
    try t.expectError(error.Overflow, latticeInto(std.math.maxInt(usize), 2, 1, &slots));
}

test "image-only second harmonic proposes opposite extrema, not a signed shape" {
    const t = std.testing;
    var pixels: [2 * 34]f64 = undefined;
    var means: [32]f64 = undefined;
    const view = g.Height{ .data = &pixels, .width = 32, .height = 2, .stride = 34 };
    @memset(&pixels, 0.4);
    try t.expect(try detect(view, 1, 0.4, &means) == null);
    for ([_]usize{ 3, 8, 16 }) |j| {
        for (0..2) |y| for (0..32) |x| {
            pixels[y * 34 + x] = 0.4 + 0.01 * @cos(tau * float(j) * float(x) / 32 + 0.4);
        };
        const candidate = try detect(view, 1, 0.4, &means);
        if (j != 8) {
            try t.expect(candidate == null);
            continue;
        }
        const m = candidate.?;
        try t.expectEqual(4, m.cycles);
        try t.expectEqualSlices(usize, &.{ 0, 36 }, &m.sites);
        try t.expectApproxEqAbs(0.2, m.phase, 1e-12);
        try t.expectEqual(@as(?f64, -1), try m.orientation(.{ 99, 100 }, .{ 0, 0 }, 0));
        try t.expect((try m.orientation(.{ 2, 4 }, .{ 1, 3 }, 0.01)) == null);
    }
}
