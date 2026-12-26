//! Local continuation across a face of the four-connected pixel grid.
const std = @import("std");
const Sample = @Vector(2, f32); // distance, perceptual brightness

fn sample(rgb: []const [3]f32, depth: []const f32, i: usize) Sample {
    const c = rgb[i];
    return .{ depth[i], @sqrt(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) };
}

// The two extrapolation errors are (b-a)-(a-l) and (b-a)-(r-b).
// Their mean changes sign on reflection. Their half difference measures
// curvature, which alone is not evidence of an occlusion.
fn support(l: Sample, a: Sample, b: Sample, r: Sample) Sample {
    const half: Sample = @splat(0.5);
    const left = a - l;
    const right = r - b;
    // A step in an outer sample must not create a phantom boundary.
    // Project the odd residual onto the observed crossing, including sign.
    const crossing = b - a;
    const residual = crossing - half * (left + right);
    const zero: Sample = @splat(0);
    const odd = @min(@max(residual, @min(zero, crossing)), @max(zero, crossing));
    const even = half * (right - left);
    const noise: Sample = .{ 0.025, 0.04 };
    return odd / (noise + @abs(odd) + @abs(even) + half * (@abs(left) + @abs(right)));
}

/// Average signed evidence before rectification so oscillating detail
/// cancels. Truncate tangent strips at borders, skip incomplete profiles.
pub fn factor(w: usize, rgb: []const [3]f32, depth: []const f32, i: usize, step: usize) f64 {
    const h = depth.len / w;
    const x = i % w;
    const y = i / w;
    const u = if (step == 1) x else y;
    const v = if (step == 1) y else x;
    const len = if (step == 1) w else h;
    const span = if (step == 1) h else w;
    const tangent = if (step == 1) w else 1;
    var sum: Sample = @splat(0);
    var count: f32 = 0;
    for ([_]usize{ 1, 3, 7 }) |s| {
        const radius = s / 2;
        if (u < s + radius + 1 or u + s + radius >= len) break;
        for (v -| radius..@min(v + radius + 1, span)) |t| {
            const a = i - v * tangent + t * tangent - (radius + 1) * step;
            const b = a + s * step;
            sum += support(sample(rgb, depth, a - s * step), sample(rgb, depth, a), sample(rgb, depth, b), sample(rgb, depth, b + s * step));
            count += 1;
        }
    }
    if (count == 0) return 1;
    const strength = @abs(sum) / @as(Sample, @splat(count));
    return 0.2 + 1.8 * strength[0] * (0.75 + 0.25 * strength[1]);
}

test "signed transport distinguishes paint, curvature and a persistent step" {
    const a: Sample = .{ 0.25, 0 };
    const b: Sample = .{ 0.5, 1 };
    const paint = support(.{ 0, 0 }, a, b, .{ 0.75, 1 });
    try std.testing.expect(paint[0] == 0 and paint[1] > 0.9);
    try std.testing.expectEqual(@as(f32, 0), support(a, b, b, a)[0]);
    try std.testing.expectEqual(@as(Sample, @splat(0)), support(a, a, a, b));
    const jump = support(a, a, b, b);
    try std.testing.expect(jump[0] > 0.9);
    try std.testing.expectEqual(-jump, support(b, b, a, a));
}

test "transport respects both axes, truncated strips and tiny frames" {
    const w = 24;
    var rgb: [w * w][3]f32 = undefined;
    var z: [w * w]f32 = undefined;
    for ([_]usize{ 1, w }) |step| {
        for (&rgb, &z, 0..) |*color, *depth, i| {
            depth.* = if (i / step % w < w / 2) 0 else 1;
            color.* = @splat(depth.*);
        }
        const edge = step * (w / 2);
        try std.testing.expect(factor(w, &rgb, &z, edge, step) > 1.8);
        try std.testing.expect(factor(w, &rgb, &z, w * w - 1, step) == 1);
        @memset(&z, 0.5);
        try std.testing.expect(factor(w, &rgb, &z, edge, step) < 0.21);
    }
    try std.testing.expectEqual(@as(f64, 1), factor(2, rgb[0..4], z[0..4], 3, 2));
}
