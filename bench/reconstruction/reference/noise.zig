//! Version 1. SplitMix64 counter finalization with a separate key per stream.
const std = @import("std");
pub const Stream = enum(u64) { phase = 1, read = 2, shot = 3 };
const step: u64 = 0x9e3779b97f4a7c15;

fn mix(x: u64) u64 {
    var z = x +% step;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

pub fn key(seed: u64, trial: u64, stream: Stream) u64 {
    return mix(mix(seed) ^ mix(trial +% (@intFromEnum(stream) << 56)));
}

pub fn uniform(k: u64, index: u64) f64 {
    // Midpoints of 2^52 equal bins keep log inputs strictly positive.
    return (@as(f64, @floatFromInt(mix(k +% index) >> 12)) + 0.5) * 0x1p-52;
}

pub fn normalPair(k: u64, index: u64) [2]f64 {
    const radius = @sqrt(-2 * @log(uniform(k, 2 * index)));
    const angle = 2 * std.math.pi * uniform(k, 2 * index + 1);
    return .{ radius * @cos(angle), radius * @sin(angle) };
}

/// Optional low-count Poisson reference via independent exponential arrival times.
/// Intended for small calibration fixtures, outside the resolution sweep.
pub fn photoelectrons(k: u64, pixel: u64, mean: f64) !u32 {
    if (!(mean >= 0 and mean <= 1024)) return error.InvalidMean;
    const base = mix(k ^ mix(pixel));
    var sum: f64 = 0;
    var count: u32 = 0;
    while (true) : (count += 1) {
        sum -= @log(uniform(base, count));
        if (sum > mean) return count;
    }
}

pub fn quantize(x: f64, bits: u5) f64 {
    std.debug.assert(bits > 0);
    const levels: f64 = @floatFromInt((@as(u32, 1) << bits) - 1);
    return @round(std.math.clamp(x, 0, 1) * levels) / levels;
}

test "stream replay, moments and quantizer endpoints" {
    const t = std.testing;
    try t.expectEqual(@as(u64, 0xe220a8397b1dcdaf), mix(0));
    const read = key(41, 7, .read);
    const shot = key(41, 7, .shot);
    try t.expect(read != shot);
    const before = normalPair(read, 71);
    var s: f64 = 0;
    var sq: f64 = 0;
    var p: f64 = 0;
    var pp: f64 = 0;
    const n = 32768;
    for (0..n) |i| {
        const v = normalPair(read, i)[0];
        s += v;
        sq += v * v;
        const c: f64 = @floatFromInt(try photoelectrons(shot, i, 4));
        p += c;
        pp += c * c;
    }
    try t.expectEqual(before, normalPair(read, 71));
    try t.expectApproxEqAbs(0, s / n, 0.03);
    try t.expectApproxEqAbs(1, sq / n, 0.04);
    try t.expectApproxEqAbs(4, p / n, 0.06);
    try t.expectApproxEqAbs(4, pp / n - (p / n) * (p / n), 0.16);
    try t.expectEqual(0, quantize(-0.1, 8));
    try t.expectEqual(1, quantize(1.1, 8));
    try t.expectEqual(128.0 / 255.0, quantize(0.5, 8));
}
