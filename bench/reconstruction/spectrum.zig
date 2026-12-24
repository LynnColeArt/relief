//! Unnormalized 32 x 32 forward DFT. Height and radiance coefficients
//! use Re(c exp(i k.x)), with one representative of each conjugate pair.
const std = @import("std");
pub const n = 32;
pub const omega: f64 = 2 * std.math.pi / @as(f64, n);
pub const Image = [n][n]f64;
pub const Complex = std.math.Complex(f64);
pub const Vector = struct {
    x: i32,
    y: i32,

    pub fn angle(k: Vector, x: usize, y: usize) f64 {
        return omega * @as(f64, @floatFromInt(k.x * @as(i32, @intCast(x)) + k.y * @as(i32, @intCast(y))));
    }

    pub fn eql(k: Vector, other: Vector) bool {
        return k.x == other.x and k.y == other.y;
    }
};

const roots = blk: {
    var table: [n / 2]Complex = undefined;
    for (&table, 0..) |*v, i| {
        const a = -omega * @as(f64, @floatFromInt(i));
        v.* = .init(@cos(a), @sin(a));
    }
    break :blk table;
};

pub fn fft(line: *[n]Complex) void {
    for (0..n) |i| {
        const j = @bitReverse(@as(u5, @intCast(i)));
        if (i < j) std.mem.swap(Complex, &line[i], &line[j]);
    }
    var half: usize = 1;
    while (half < n) : (half *= 2) {
        var base: usize = 0;
        while (base < n) : (base += 2 * half) {
            for (0..half) |j| {
                const a = line[base + j];
                const b = line[base + j + half].mul(roots[j * (n / 2 / half)]);
                line[base + j] = a.add(b);
                line[base + j + half] = a.sub(b);
            }
        }
    }
}

pub const Spectrum = struct {
    bins: [n][n]Complex,

    pub fn from(image: *const Image) Spectrum {
        var result: Spectrum = undefined;
        for (image, &result.bins) |row, *line| {
            for (row, line) |v, *z| z.* = .init(v, 0);
            fft(line);
        }
        for (0..n) |x| {
            var column: [n]Complex = undefined;
            for (&column, 0..) |*z, y| z.* = result.bins[y][x];
            fft(&column);
            for (column, 0..) |z, y| result.bins[y][x] = z;
        }
        return result;
    }

    pub fn at(s: *const Spectrum, k: Vector) Complex {
        const v = s.bins[@intCast(@mod(k.y, n))][@intCast(@mod(k.x, n))];
        return .init(v.re * (2.0 / @as(f64, n * n)), v.im * (2.0 / @as(f64, n * n)));
    }

    /// Exclude DC and both Nyquist axes. Do not count the conjugate twice.
    pub fn strongest(s: *const Spectrum) [2]Vector {
        var peaks: [2]Vector = undefined;
        var power = [_]f64{ -1, -1 };
        for (0..n / 2) |y| {
            for (0..n) |x| {
                if (x == n / 2 or (y == 0 and (x == 0 or x > n / 2))) continue;
                const z = s.bins[y][x];
                const p = z.re * z.re + z.im * z.im;
                if (p <= power[1]) continue;
                const index: usize = if (p > power[0]) 0 else 1;
                if (index == 0 and power[0] >= 0) {
                    peaks[1] = peaks[0];
                    power[1] = power[0];
                }
                power[index] = p;
                peaks[index] = .{ .x = if (x < n / 2) @intCast(x) else @as(i32, @intCast(x)) - n, .y = @intCast(y) };
            }
        }
        return peaks;
    }
};

test "signed oblique coefficients, DC rejection and conjugate exclusion" {
    const a = Vector{ .x = -7, .y = 5 };
    const b = Vector{ .x = 4, .y = 0 };
    var img: Image = undefined;
    for (&img, 0..) |*row, y| for (row, 0..) |*p, x| {
        p.* = 3 + @sin(a.angle(x, y)) - 0.5 * @cos(b.angle(x, y));
    };
    const s = Spectrum.from(&img);
    try std.testing.expectEqualDeep([2]Vector{ a, b }, s.strongest());
    try std.testing.expectApproxEqAbs(-1, s.at(a).im, 1e-12);
    try std.testing.expectApproxEqAbs(-0.5, s.at(b).re, 1e-12);
}
