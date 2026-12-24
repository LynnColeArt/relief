// Orthographic, periodic, unit pixel pitch. Run with zig test experiments/corrugation.zig.
const std = @import("std");
const expect = std.testing.expect;
const count = 256;
const Signal = [count]f64;
const albedo = 0.6;
const amplitude = 0.05;
const noise_sd = 0.005;
const normal_light = @sqrt(0.5);

fn radiance(slope: f64, lateral: f64) f64 {
    return albedo * (normal_light + lateral * slope) / @sqrt(1 + slope * slope);
}

fn blur(input: Signal) Signal {
    var output: Signal = @splat(0);
    const taps = [_]f64{ 1, 4, 6, 4, 1 };
    for (&output, 0..) |*y, i| {
        for (taps, 0..) |w, j| y.* += w * input[(i + count + j - 2) % count] / 16;
    }
    return output;
}

fn sineCoefficient(input: Signal, omega: f64) f64 {
    var sum: f64 = 0;
    for (input, 0..) |value, i| sum += value * @sin(omega * @as(f64, @floatFromInt(i)));
    return 2 * sum / count;
}

test "signed amplitude from one known frequency and phase" {
    std.debug.print("\nperiod  azimuth  contrast   mean_A    sd_A\n", .{});
    for ([_]f64{ 4, 8, 16, 32, 64 }) |period| {
        const omega = 2 * std.math.pi / period;
        const transfer = std.math.pow(f64, @cos(omega / 2), 4);
        for ([_]f64{ 0, 75, 90 }) |angle| {
            const lateral = if (angle == 90) 0 else normal_light * @cos(angle * std.math.pi / 180);
            var line: Signal = undefined;
            for (&line, 0..) |*value, i| {
                const slope = -amplitude * omega * @sin(omega * @as(f64, @floatFromInt(i)));
                value.* = radiance(slope, lateral);
                // An alternative flat surface gives the same radiance before blur.
                const paint = value.* / normal_light;
                try expect(paint > 0 and paint < 1);
                try expect(@abs(paint * normal_light - value.*) < 1e-15);
                if (lateral == 0) try expect(value.* == radiance(-slope, lateral));
            }
            const contrast = -sineCoefficient(blur(line), omega);
            try expect(@abs(contrast + transfer * sineCoefficient(line, omega)) < 1e-13);
            std.debug.print("{d:6}  {d:7}  {d:8.6}", .{ period, angle, contrast });
            const gain = albedo * lateral * omega * transfer;
            if (gain == 0) {
                try expect(@abs(contrast) < 1e-13);
                std.debug.print("  ambiguous\n", .{});
                continue;
            }
            const mean = contrast / gain;
            const sd = noise_sd * @sqrt(@as(f64, 2) / count) / gain;
            const peak = amplitude * omega;
            try expect(mean >= amplitude / @sqrt(1 + peak * peak) - 1e-13);
            try expect(mean <= amplitude + 1e-13);
            std.debug.print("  {d:8.6}  {d:8.6}\n", .{ mean, sd });
        }
    }
}
