//! One synchronous graph step on the discrepancy between the cut and its prior.
const std = @import("std");
const disjoint = @import("../plane.zig").disjoint;
const RGB = [3]f32;
pub const Mode = enum(u8) { local, shrink, linked };
pub const Report = struct { supported: usize = 0, links: usize = 0 };

const Field = struct {
    rgb: []const RGB,
    prior: []const f32,
    ids: []const u32,
    fit: []const f32,

    fn affinity(f: Field, i: usize, j: usize) f32 {
        const dz = (f.prior[i] - f.prior[j]) / 0.10;
        var d = dz * dz;
        if (d >= 1) return 0;
        for (f.rgb[i], f.rgb[j]) |a, b| {
            const c = @sqrt(a) - @sqrt(b);
            d += c * c / (3 * 0.15 * 0.15);
        }
        const t = @max(0, 1 - d);
        return t * t;
    }

    fn residual(f: Field, i: usize) f32 {
        return f.fit[i] - f.prior[i];
    }
};

/// Local uses the eight adjacent sites. Linked also consults distant owners
/// across an intervening third owner. Shrink uses the identical extra weights
/// with zero incoming residual to isolate the effect of transferring values.
pub fn solve(w: usize, h: usize, rgb: []const RGB, prior: []const f32, ids: []const u32, fit: []const f32, mode: Mode, out: []f32) !Report {
    return filtered(w, h, rgb, prior, ids, fit, mode, out, null);
}

pub fn filtered(w: usize, h: usize, rgb: []const RGB, prior: []const f32, ids: []const u32, fit: []const f32, mode: Mode, out: []f32, gate: anytype) !Report {
    const n = try std.math.mul(usize, w, h);
    if (w < 2 or h < 2 or n > 4096 * 4096 or rgb.len != n or prior.len != n or ids.len != n or fit.len != n or out.len != n) return error.InvalidShape;
    inline for (.{ rgb, prior, ids, fit }) |input| try disjoint(input, out);
    for (rgb, prior, fit) |pixel, z, v| {
        if (!(z >= 0 and z <= 1 and v >= 0 and v <= 1)) return error.InvalidDepth;
        for (pixel) |c| if (!(c >= 0 and c <= 1)) return error.InvalidColor;
    }
    const f = Field{ .rgb = rgb, .prior = prior, .ids = ids, .fit = fit };
    const unit = @max(4, 2 * (@min(w, h) / 64));
    var report = Report{};
    for (out, 0..) |*value, i| {
        const x = i % w;
        const y = i / w;
        var mass: f32 = 4;
        var sum = mass * f.residual(i);
        var linked = false;
        for ([_]usize{ 1, unit, 2 * unit, 4 * unit }) |r| {
            if (r > 1 and mode == .local) break;
            const offsets = [_]usize{ r, r * w, r * (w + 1), r * (w - 1) };
            const right = x + r < w;
            const left = x >= r;
            const down = y + r < h;
            const up = y >= r;
            const plus = [_]bool{ right, down, down and right, down and left };
            const minus = [_]bool{ left, up, up and left, up and right };
            for (offsets, plus, minus) |offset, forward, backward| {
                for ([_]bool{ true, false }) |positive| {
                    if (!(if (positive) forward else backward)) continue;
                    const j = if (positive) i + offset else i - offset;
                    if (r > 1) {
                        if (ids[i] == ids[j]) continue;
                        const mid = ids[(i + j) / 2];
                        if (mid == ids[i] or mid == ids[j]) continue;
                    }
                    const weight = f.affinity(i, j);
                    if (weight == 0) continue;
                    if (@TypeOf(gate) != @TypeOf(null) and r > 1 and !gate.accept(i, j)) continue;
                    mass += weight;
                    if (r > 1) {
                        linked = true;
                        report.links += 1;
                        if (mode == .shrink) continue;
                    }
                    sum += weight * f.residual(j);
                }
            }
        }
        report.supported += @intFromBool(linked);
        value.* = std.math.clamp(prior[i] + sum / mass, 0, 1);
    }
    return report;
}

test "only a third owner enables distant residual transfer" {
    const t = std.testing;
    const rgb: [10]RGB = @splat(@splat(0.5));
    var prior: [10]f32 = @splat(0.5);
    var ids = [_]u32{ 0, 0, 1, 2, 2, 0, 0, 1, 2, 2 };
    const fit = [_]f32{ 0.5, 0.5, 0.1, 0.625, 0.625, 0.5, 0.5, 0.1, 0.625, 0.625 };
    var out: [10]f32 = undefined;
    const report = try solve(5, 2, &rgb, &prior, &ids, &fit, .linked, &out);
    try t.expectEqual(4, report.supported);
    try t.expectEqual(4, report.links);
    try t.expectApproxEqAbs(@as(f32, 0.515625), out[0], 1e-6);
    _ = try solve(5, 2, &rgb, &prior, &ids, &fit, .shrink, &out);
    try t.expectEqual(@as(f32, 0.5), out[0]);
    prior[4] = 0.9;
    prior[9] = 0.9;
    try t.expectEqual(0, (try solve(5, 2, &rgb, &prior, &ids, &fit, .linked, &out)).links);
    @memset(&prior, 0.5);
    ids[2] = 0;
    ids[7] = 2;
    try t.expectEqual(0, (try solve(5, 2, &rgb, &prior, &ids, &fit, .linked, &out)).links);
    try t.expectError(error.OverlappingBuffers, solve(5, 2, &rgb, &prior, &ids, &fit, .local, &prior));
}

test "constant residual on a tilted prior survives all supported links" {
    const t = std.testing;
    const rgb: [45]RGB = @splat(@splat(0.25));
    var prior: [45]f32 = undefined;
    var fit: [45]f32 = undefined;
    var ids: [45]u32 = undefined;
    for (0..45) |i| {
        prior[i] = 0.25 + @as(f32, @floatFromInt(i % 9)) / 128;
        fit[i] = prior[i] + 0.125;
        ids[i] = @intCast((i % 9) / 3);
    }
    var out: [45]f32 = undefined;
    const report = try solve(9, 5, &rgb, &prior, &ids, &fit, .linked, &out);
    try t.expect(report.supported > 0);
    for (fit, out) |a, b| try t.expectApproxEqAbs(a, b, 1e-6);
}
