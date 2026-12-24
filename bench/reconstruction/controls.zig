//! The known-mode projection is a calibration instrument, never a blind estimator.
const std = @import("std");
const sensor = @import("reference/sensor.zig");
const Light = @import("reference/light.zig").Light;
const Row = sensor.Row;
const tau = 2 * std.math.pi;

pub const Result = struct {
    period: u8,
    azimuth: u8,
    contrast: f64,
    amplitude: ?f64,
    sd: ?f64,
};

fn fundamental(row: *const Row, omega: f64) f64 {
    var total: f64 = 0;
    for (row, 0..) |v, i| total -= v * @sin(omega * @as(f64, @floatFromInt(i)));
    return total / (sensor.width / 2);
}

pub fn regression() ![15]Result {
    var results: [15]Result = undefined;
    var index: usize = 0;
    for ([_]u8{ 4, 8, 16, 32, 64 }) |period| {
        const omega = tau / @as(f64, @floatFromInt(period));
        const response = std.math.pow(f64, @cos(omega / 2), 4);
        for ([_]u8{ 0, 75, 90 }) |azimuth| {
            const light = Light.tilted(azimuth);
            const profile = try sensor.ideal(@intCast(sensor.width / @as(usize, period)), 0.05, 0, light);
            const blurred = sensor.periodicBlur(profile.exposure);
            const contrast = fundamental(&blurred, omega);
            if (@abs(contrast - response * fundamental(&profile.exposure, omega)) > 1e-12) return error.WrongOpticalGain;
            const gain = sensor.albedo * light.direction[0] * omega * response;
            var r = Result{ .period = period, .azimuth = azimuth, .contrast = contrast, .amplitude = null, .sd = null };
            if (gain == 0) {
                if (@abs(contrast) > 1e-12) return error.NonzeroNullMode;
            } else {
                const a = contrast / gain;
                const peak = 0.05 * omega;
                if (!(a >= 0.05 / @sqrt(1 + peak * peak) - 1e-12 and a <= 0.05 + 1e-12)) return error.AmplitudeBias;
                r.amplitude = a;
                r.sd = 0.005 * @sqrt(2.0 / 256.0) / gain;
            }
            results[index] = r;
            index += 1;
        }
    }
    return results;
}

test "all fifteen cells reproduce the retained experiment" {
    const rows = try regression();
    const expected = [_]f64{ 0.049846, 0.049971, 0.049993, 0.049998, 0.050000 };
    const sd = [_]f64{ 0.002653, 0.010249, 0.001820, 0.007034, 0.002867, 0.011076, 0.005409, 0.020897, 0.010662, 0.041193 };
    for (rows, 0..) |r, i| {
        if (r.azimuth == 90) {
            try std.testing.expect(r.amplitude == null and r.sd == null);
        } else {
            try std.testing.expectApproxEqAbs(expected[i / 3], r.amplitude.?, 1e-6);
            try std.testing.expectApproxEqAbs(sd[2 * (i / 3) + i % 3], r.sd.?, 1e-6);
        }
    }
}
