//! Relative bas-relief from uncalibrated linear RGB. Positive relief is near.
//! Local log contrast removes constant exposure. A dyadic
//! sum of odd exponential filters integrates directional shading.
const std = @import("std");
const disjoint = @import("../plane.zig").disjoint;
const RGB = [3]f32;
pub const Options = struct {
    /// Clockwise radians from image right. Null selects an axis from the image.
    azimuth: ?f32 = null,
    /// Select the opposite sign of the inferred axis.
    flip_auto: bool = false,
    /// Maximum bright-is-raised prior weight, reduced for directional images.
    convexity: f32 = 0.65,
    /// Largest dyadic step in pixels.
    radius: usize = 16,
};
pub const Report = struct { azimuth: f32, exposure: f32, anisotropy: f32 };

const Pixel = struct {
    value: f32,
    response: f32 = 0,
    low: f32 = 0,
    high: f32 = 0,
    right: f32 = 0,
    down: f32 = 0,
    x: f32 = 0,
    y: f32 = 0,
    bump: f32 = 0,
    support: f32 = 0,
    quality: f32,
};

fn luminance(c: RGB) f32 {
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}
fn sq(x: f32) f32 {
    return x * x;
}

// A change of material can produce an arbitrary jump in intensity.
// Compare normalized RGB and attenuate large achromatic steps too.
fn conductance(a: RGB, b: RGB, delta: f32) f32 {
    const sa = @max(a[0] + a[1] + a[2], 1e-12);
    const sb = @max(b[0] + b[1] + b[2], 1e-12);
    var color: f32 = 0;
    for (a, b) |u, v| color += sq(u / sa - v / sb);
    if (color > 0.02 or @abs(delta) > 1.2) return 0;
    return 1 / (1 + 100 * color + sq(sq(delta / 0.5)));
}

const Axis = enum { horizontal, vertical };
fn filter(comptime axis: Axis, comptime field: []const u8, p: []Pixel, width: usize, decay: f32) void {
    const stride = if (axis == .horizontal) 1 else width;
    const edge = if (axis == .horizontal) "right" else "down";
    // Causal and anticausal means, reset at boundaries by zero conductance.
    // Work on the full grid at every scale to avoid decimation artifacts.
    for (p, 0..) |*q, i| {
        q.low = @field(q, field);
        if (i >= stride) {
            const prev = p[i - stride];
            q.low += decay * @field(prev, edge) * (prev.low - @field(q, field));
        }
    }
    var i = p.len;
    while (i != 0) {
        i -= 1;
        const q = &p[i];
        q.high = @field(q, field);
        if (i + stride < p.len) q.high += decay * @field(q, edge) * (p[i + stride].high - @field(q, field));
    }
}

fn pass(comptime axis: Axis, p: []Pixel, width: usize, step: usize) void {
    const component = if (axis == .horizontal) "x" else "y";
    const scale: f32 = @floatFromInt(step);
    const decay = @exp(-1.5 / scale);
    filter(axis, "value", p, width, decay);
    for (p) |*q| {
        q.response = q.high - q.low;
        q.support += @abs(q.low - q.value) + @abs(q.high - q.value);
        q.value = 0.5 * (q.low + q.high);
    }
    // Smooth each directional response across scanlines before summing.
    filter(if (axis == .horizontal) .vertical else .horizontal, "response", p, width, decay);
    for (p) |*q| @field(q, component) += scale * (q.low + q.high) * 0.16;
}

/// One temporary allocation. Outputs are contiguous row-major scalar planes.
pub fn solve(allocator: std.mem.Allocator, width: usize, height: usize, rgb: []const RGB, options: Options, relief: []f32, confidence: []f32) !Report {
    const n = try std.math.mul(usize, width, height);
    if (width < 2 or height < 2 or n != rgb.len or n != relief.len or n != confidence.len) return error.InvalidShape;
    if (!(options.convexity >= 0 and options.convexity <= 1) or options.radius == 0 or !std.math.isFinite(options.azimuth orelse 0)) return error.InvalidParameter;
    try disjoint(rgb, relief);
    try disjoint(rgb, confidence);
    try disjoint(relief, confidence);
    var sum: f64 = 0;
    for (rgb) |c| {
        for (c) |v| if (!(v >= 0 and v <= 1)) return error.InvalidColor;
        sum += luminance(c);
    }
    const exposure: f32 = @floatCast(sum / @as(f64, @floatFromInt(n)));
    const floor = @max(1e-10, 0.04 * exposure);
    const p = try allocator.alloc(Pixel, n);
    defer allocator.free(p);
    for (p, rgb) |*q, c| {
        const y = luminance(c);
        q.* = .{ .value = @log((y + floor) / (exposure + floor)), .quality = if (@max(c[0], c[1], c[2]) >= 0.999) 0 else y / (y + floor) };
    }
    for (p, 0..) |*q, i| {
        if (i % width + 1 < width) q.right = conductance(rgb[i], rgb[i + 1], p[i + 1].value - q.value);
        if (i + width < n) q.down = conductance(rgb[i], rgb[i + width], p[i + width].value - q.value);
    }
    var step: usize = 1;
    while (step <= @min(options.radius, @min(width, height) / 2)) : (step *= 2) {
        for (p, relief) |q, *before| before.* = q.value;
        pass(.horizontal, p, width, step);
        pass(.vertical, p, width, step);
        const scale: f32 = @floatFromInt(step);
        for (p, relief) |*q, before| q.response = before - q.value;
        // Low-pass the band at a fraction of its own scale. Otherwise
        // noisy conductance differences are amplified by coarse weights.
        const decay = @exp(-4 / scale);
        filter(.horizontal, "response", p, width, decay);
        for (p) |*q| q.response = 0.5 * (q.low + q.high);
        filter(.vertical, "response", p, width, decay);
        for (p) |*q| q.bump += scale * 0.5 * (q.low + q.high);
    }
    // Dominant response axis under an isotropic surface prior. Resolve the
    // sign toward the upper hemisphere, with a weak upper-left tie breaker.
    var xx: f64 = 0;
    var xy: f64 = 0;
    var yy: f64 = 0;
    for (p) |q| {
        const w = q.quality / (1 + sq(q.x) + sq(q.y));
        xx += w * q.x * q.x;
        xy += w * q.x * q.y;
        yy += w * q.y * q.y;
    }
    const mag = @sqrt((xx - yy) * (xx - yy) + 4 * xy * xy);
    const anisotropy: f32 = @floatCast(mag / (xx + yy + 1e-12));
    const axis: f32 = @floatCast(0.5 * std.math.atan2(2 * xy + 0.1 * (xx + yy + 1e-12), xx - yy));
    const upper = if (axis > 0) axis - std.math.pi else axis;
    const angle = options.azimuth orelse if (options.flip_auto) upper + std.math.pi else upper;
    const u = @cos(angle);
    const v = @sin(angle);
    // A strongly directional image already constrains the shading axis.
    // Avoid shifting such corrugations a quarter period toward brightness.
    const mix = options.convexity * sq(1 - sq(anisotropy));
    for (p, relief, confidence) |q, *h, *c| {
        const along = u * q.x + v * q.y;
        const across = u * q.y - v * q.x;
        h.* = (1 - mix) * along + mix * q.bump;
        // Agreement of the two directional estimates at azimuth +/-30°.
        // A brightness prior on its own provides no geometric evidence.
        const stable = 3 * sq(along) / (3 * sq(along) + sq(across) + 0.0001);
        const certainty = if (options.azimuth == null) 0.25 + 0.75 * anisotropy else 1;
        c.* = @sqrt(q.quality * stable * certainty * (q.support / (0.3 + q.support)) * (1 - mix));
    }
    return .{ .azimuth = angle, .exposure = exposure, .anisotropy = anisotropy };
}

test "flat dark inputs and material steps supply no directional evidence" {
    var rgb: [35]RGB = undefined;
    for (&rgb, 0..) |*c, i| c.* = if (i % 7 < 3) .{ 0.1, 0.01, 0.01 } else .{ 0.01, 0.3, 0.01 };
    var z: [35]f32 = undefined;
    var c: [35]f32 = undefined;
    _ = try solve(std.testing.allocator, 7, 5, &rgb, .{}, &z, &c);
    for (z, c) |h, w| {
        try std.testing.expectEqual(0, h);
        try std.testing.expectEqual(0, w);
    }
    try std.testing.expectError(error.OverlappingBuffers, solve(std.testing.allocator, 7, 5, &rgb, .{}, &z, &z));
}
