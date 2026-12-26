//! Continuous sinusoidal height and slope Jacobians on a unit-pitch tile.
//! The coordinate origin is the center of the pixel centers. There is no
//! periodic boundary condition. Frequencies are cycles across width/height.
const std = @import("std");

/// Cosine coefficient, sine coefficient, horizontal and vertical frequencies.
pub const Mode = [4]f64;

/// Append xx, xy, yy of the phase Hessian in cycles per tile squared.
/// In centered tile coordinates r the local frequency is (u,v) + H r.
pub const Chirp = [7]f64;

/// A chirp multiplied by a circular Gaussian. The last three entries are
/// the center in pixels relative to the tile center, and log(sigma in pixels).
/// Phase coefficients still refer to the tile center.
pub const Packet = [10]f64;

/// Same layout as evaluate with ten parameters per packet, including
/// product-rule contributions from the envelope's spatial derivatives.
pub fn evaluatePackets(width: usize, height: usize, modes: []const Packet, out: []f64) !void {
    return evaluateImpl(10, width, height, modes, out);
}

fn scale(n: usize) f64 {
    return 2 * std.math.pi / @as(f64, @floatFromInt(n));
}

/// The first three planes are z, dz/dx, dz/dy. The following planes
/// hold derivatives in [mode][parameter][component][pixel] order.
pub fn evaluate(width: usize, height: usize, modes: []const Mode, out: []f64) !void {
    return evaluateImpl(4, width, height, modes, out);
}

/// Same layout as evaluate, with seven parameters per mode.
pub fn evaluateChirps(width: usize, height: usize, modes: []const Chirp, out: []f64) !void {
    return evaluateImpl(7, width, height, modes, out);
}

fn evaluateImpl(comptime count: usize, width: usize, height: usize, modes: []const [count]f64, out: []f64) !void {
    if (width == 0 or height == 0) return error.InvalidShape;
    const n = try std.math.mul(usize, width, height);
    const planes = try std.math.add(usize, 3, try std.math.mul(usize, 3 * count, modes.len));
    if (out.len != try std.math.mul(usize, n, planes)) return error.ShapeMismatch;
    try @import("../plane.zig").disjoint(modes, out);
    for (modes) |m| {
        for (m) |v| if (!std.math.isFinite(v)) return error.NonFinite;
        if (count == 10) {
            const inv = @exp(-2 * m[9]);
            if (!(inv > 0 and std.math.isFinite(inv))) return error.InvalidWidth;
            // Keep the squared distance finite even where the envelope underflows.
            const x_max = @abs(m[7]) + 0.5 * @as(f64, @floatFromInt(width - 1));
            const y_max = @abs(m[8]) + 0.5 * @as(f64, @floatFromInt(height - 1));
            if (!std.math.isFinite((x_max * x_max + y_max * y_max) * inv)) return error.InvalidEnvelope;
        }
    }
    const sx = scale(width);
    const sy = scale(height);
    @memset(out[0 .. 3 * n], 0);
    for (modes, 0..) |m, i| {
        const a, const b, const u, const v = m[0..4].*;
        const xx, const xy, const yy = if (count >= 7) m[4..7].* else [3]f64{ 0, 0, 0 };
        const tau = 2 * std.math.pi;
        const jac = out[(3 + 3 * count * i) * n ..];
        const precision = if (count == 10) @exp(-2 * m[9]) else 0;
        const turn = xx * sx * sx / tau;
        const tc = @cos(turn);
        const ts = @sin(turn);
        for (0..height) |y| {
            const dy = sy * (@as(f64, @floatFromInt(y)) - 0.5 * @as(f64, @floatFromInt(height - 1)));
            var dc = @cos(u * sx);
            var ds = @sin(u * sx);
            var c: f64 = 0;
            var s: f64 = 0;
            for (0..width) |x| {
                const dx = sx * (@as(f64, @floatFromInt(x)) - 0.5 * @as(f64, @floatFromInt(width - 1)));
                const rx = dx / tau;
                const ry = dy / tau;
                const kx = sx * (u + xx * rx + xy * ry);
                const ky = sy * (v + xy * rx + yy * ry);
                // Bound accumulated roundoff on wide images.
                if (x % 128 == 0) {
                    const angle = u * dx + v * dy + (xx * dx * rx + yy * dy * ry) * 0.5 + xy * dx * ry;
                    c = @cos(angle);
                    s = @sin(angle);
                    if (count >= 7) {
                        dc = @cos(kx + 0.5 * turn);
                        ds = @sin(kx + 0.5 * turn);
                    }
                }
                const z = a * c + b * s;
                const t = b * c - a * s;
                const j = y * width + x;
                const tx = if (count == 10) @as(f64, @floatFromInt(x)) - 0.5 * @as(f64, @floatFromInt(width - 1)) - m[7] else 0;
                const ty = if (count == 10) @as(f64, @floatFromInt(y)) - 0.5 * @as(f64, @floatFromInt(height - 1)) - m[8] else 0;
                const distance = (tx * tx + ty * ty) * precision;
                const envelope = if (count == 10) @exp(-0.5 * distance) else 1;
                const gx = -tx * precision;
                const gy = -ty * precision;
                const height_value = envelope * z;
                const p = envelope * (kx * t + gx * z);
                const q = envelope * (ky * t + gy * z);
                out[j] += height_value;
                out[n + j] += p;
                out[2 * n + j] += q;
                const phase = [_]f64{ 0, 0, dx, dy, 0.5 * dx * rx, dx * ry, 0.5 * dy * ry };
                const du = [_]f64{ 0, 0, 1, 0, rx, ry, 0 };
                const dv = [_]f64{ 0, 0, 0, 1, 0, rx, ry };
                inline for (0..@min(7, count)) |k| {
                    const dz = switch (k) {
                        0 => c,
                        1 => s,
                        else => phase[k] * t,
                    };
                    const dt = switch (k) {
                        0 => -s,
                        1 => c,
                        else => -phase[k] * z,
                    };
                    jac[3 * k * n + j] = envelope * dz;
                    jac[(3 * k + 1) * n + j] = envelope * (kx * dt + du[k] * sx * t + gx * dz);
                    jac[(3 * k + 2) * n + j] = envelope * (ky * dt + dv[k] * sy * t + gy * dz);
                }
                if (count == 10) {
                    // Parameter derivatives of log E and its spatial gradient.
                    const de = [_]f64{ -gx, -gy, distance };
                    const dgx = [_]f64{ precision, 0, -2 * gx };
                    const dgy = [_]f64{ 0, precision, -2 * gy };
                    inline for (0..3) |k| {
                        jac[(21 + 3 * k) * n + j] = height_value * de[k];
                        jac[(22 + 3 * k) * n + j] = p * de[k] + height_value * dgx[k];
                        jac[(23 + 3 * k) * n + j] = q * de[k] + height_value * dgy[k];
                    }
                }
                const next = c * dc - s * ds;
                s = s * dc + c * ds;
                c = next;
                if (count >= 7) {
                    const step = dc * tc - ds * ts;
                    ds = ds * tc + dc * ts;
                    dc = step;
                }
            }
        }
    }
}

test "continuous wave derivatives agree with central differences across recurrence restart" {
    const t = std.testing;
    var modes = [_]Mode{ .{ 0.2, -0.13, 4.5, 0 }, .{ 0.1, 0.25, -6.23, 1.35 } };
    const n = 131 * 3;
    var out: [27 * n]f64 = undefined;
    var plus: [27 * n]f64 = undefined;
    var minus: [27 * n]f64 = undefined;
    try evaluate(131, 3, &modes, &out);
    for (0..8) |i| {
        const v = &modes[i / 4][i % 4];
        const old = v.*;
        v.* = old + 1e-6;
        try evaluate(131, 3, &modes, &plus);
        v.* = old - 1e-6;
        try evaluate(131, 3, &modes, &minus);
        v.* = old;
        for (0..3 * n) |j| try t.expectApproxEqAbs(out[(i + 1) * 3 * n + j], (plus[j] - minus[j]) / 2e-6, 1e-7);
    }
    try t.expectError(error.ShapeMismatch, evaluate(1, 1, &modes, &out));
    modes[0][0] = std.math.nan(f64);
    try t.expectError(error.NonFinite, evaluate(131, 3, &modes, &out));
}

test "chirp derivatives include the spatial variation of local frequency" {
    const t = std.testing;
    var m = [_]Chirp{.{ 0.31, -0.14, 3.72, 0.25, -2.1, 1.4, 0.72 }};
    const n = 137 * 5;
    var data: [24 * n]f64 = undefined;
    var plus: [24 * n]f64 = undefined;
    var minus: [24 * n]f64 = undefined;
    try evaluateChirps(137, 5, &m, &data);
    for (0..7) |i| {
        const old = m[0][i];
        m[0][i] = old + 1e-5;
        try evaluateChirps(137, 5, &m, &plus);
        m[0][i] = old - 1e-5;
        try evaluateChirps(137, 5, &m, &minus);
        m[0][i] = old;
        for (0..3 * n) |j| try t.expectApproxEqAbs(data[(i + 1) * 3 * n + j], (plus[j] - minus[j]) / 2e-5, 2e-7);
    }
    try t.expectError(error.ShapeMismatch, evaluateChirps(137, 5, &m, data[0..n]));
}

test "packet derivatives include envelope gradients and log width" {
    const t = std.testing;
    var m = [_]Packet{.{ 0.31, -0.14, 3.72, 0.25, -2.1, 1.4, 0.72, 1.3, -2.8, @log(@as(f64, 3)) }};
    const n = 19 * 13;
    var data: [33 * n]f64 = undefined;
    var plus: [33 * n]f64 = undefined;
    var minus: [33 * n]f64 = undefined;
    try evaluatePackets(19, 13, &m, &data);
    for (0..10) |i| {
        const old = m[0][i];
        m[0][i] = old + 1e-5;
        try evaluatePackets(19, 13, &m, &plus);
        m[0][i] = old - 1e-5;
        try evaluatePackets(19, 13, &m, &minus);
        m[0][i] = old;
        for (0..3 * n) |j| try t.expectApproxEqAbs(data[(i + 1) * 3 * n + j], (plus[j] - minus[j]) / 2e-5, 2e-7);
    }
    m[0][7] = 1e200;
    try t.expectError(error.InvalidEnvelope, evaluatePackets(19, 13, &m, &data));
    m[0][9] = -1000;
    try t.expectError(error.InvalidWidth, evaluatePackets(19, 13, &m, &data));
}
