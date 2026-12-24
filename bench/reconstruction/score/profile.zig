//! Evaluate a prescribed spatial mode after inference. Missing support is a miss.
const std = @import("std");
const tau = 2 * std.math.pi;

pub const Basis = struct {
    cos: [256]f64,
    sin: [256]f64,

    pub fn init(cycles: u8) Basis {
        var result: Basis = undefined;
        for (&result.cos, &result.sin, 0..) |*c, *s, i| {
            const phase = tau * @as(f64, @floatFromInt(i * cycles)) / 256;
            c.* = @cos(phase);
            s.* = @sin(phase);
        }
        return result;
    }
};

pub const Field = struct { height: []const f64, slope: []const f64, valid: ?[]const u8 = null };
pub const Reason = enum { complete, missing, flat_truth, no_target_mode, rank_loss };
pub const Metrics = struct {
    eligible: usize = 0,
    covered: usize = 0,
    reason: Reason = .missing,
    rms_height: ?f64 = null,
    rms_slope: ?f64 = null,
    median_deg: ?f64 = null,
    p90_deg: ?f64 = null,
    gain: ?f64 = null,
    phase_deg: ?f64 = null,
    leakage: ?f64 = null,
    resolved: bool = false,
};

pub fn angle(a: [3]f64, b: [3]f64) f64 {
    const x = a[1] * b[2] - a[2] * b[1];
    const y = a[2] * b[0] - a[0] * b[2];
    const z = a[0] * b[1] - a[1] * b[0];
    const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    return std.math.atan2(@sqrt(x * x + y * y + z * z), dot) * 180 / std.math.pi;
}

fn supported(f: Field, i: usize) bool {
    return f.valid == null or f.valid.?[i] != 0;
}

fn sq(v: f64) f64 {
    return v * v;
}

/// One connected profile, with a free additive offset unless anchored.
/// Eliminate the intercept by centering before solving the two-by-two Gram system.
pub fn measure(basis: *const Basis, truth: Field, prediction: Field, anchored: bool) !Metrics {
    for ([_]Field{ truth, prediction }) |f| {
        if (f.height.len != 256 or f.slope.len != 256 or (f.valid != null and f.valid.?.len != 256)) return error.WrongLength;
    }
    var r = Metrics{};
    var means: [4]f64 = @splat(0);
    var slopes: f64 = 0;
    var angles: [256]f64 = undefined;
    for (0..256) |i| {
        if (!supported(truth, i)) continue;
        r.eligible += 1;
        if (!supported(prediction, i)) continue;
        const a = truth.slope[i];
        const b = prediction.slope[i];
        if (!std.math.isFinite(a) or !std.math.isFinite(b) or !std.math.isFinite(truth.height[i]) or !std.math.isFinite(prediction.height[i])) return error.NonFinite;
        angles[r.covered] = angle(.{ a, 0, -1 }, .{ b, 0, -1 });
        slopes += sq(b - a);
        means[0] += basis.cos[i];
        means[1] += basis.sin[i];
        means[2] += truth.height[i];
        means[3] += prediction.height[i];
        r.covered += 1;
    }
    if (r.covered == 0) return r;
    const n: f64 = @floatFromInt(r.covered);
    for (&means) |*m| m.* /= n;
    std.mem.sort(f64, angles[0..r.covered], {}, std.sort.asc(f64));
    r.median_deg = 0.5 * (angles[(r.covered - 1) / 2] + angles[r.covered / 2]);
    r.p90_deg = angles[(9 * r.covered - 1) / 10];
    r.rms_slope = @sqrt(slopes / n);
    var cc: f64 = 0;
    var cs: f64 = 0;
    var ss: f64 = 0;
    var rhs: [2][2]f64 = @splat(@splat(0));
    var err: f64 = 0;
    for (0..256) |i| {
        if (!supported(truth, i) or !supported(prediction, i)) continue;
        const c = basis.cos[i] - means[0];
        const s = basis.sin[i] - means[1];
        cc += c * c;
        cs += c * s;
        ss += s * s;
        const u = truth.height[i] - means[2];
        const v = prediction.height[i] - means[3];
        err += sq(if (anchored) prediction.height[i] - truth.height[i] else v - u);
        for (&rhs, [_]f64{ u, v }) |*row, h| {
            row[0] += c * h;
            row[1] += s * h;
        }
    }
    r.rms_height = @sqrt(err / n);
    if (r.covered != r.eligible) return r;
    const det = cc * ss - cs * cs;
    if (det <= 1e-12 * n * n) {
        r.reason = .rank_loss;
        return r;
    }
    // C = a - i b for a*cos + b*sin.
    for (&rhs) |*row| row.* = .{ (ss * row[0] - cs * row[1]) / det, (cc * row[1] - cs * row[0]) / det };
    const a = rhs[0];
    const b = rhs[1];
    var residual: f64 = 0;
    for (0..256) |i| {
        if (!supported(truth, i)) continue;
        residual += sq(prediction.height[i] - means[3] - b[0] * (basis.cos[i] - means[0]) - b[1] * (basis.sin[i] - means[1]));
    }
    r.leakage = residual / n;
    const amp = @sqrt(sq(a[0]) + sq(a[1]));
    const pred = @sqrt(sq(b[0]) + sq(b[1]));
    if (amp < 1e-12) {
        r.reason = .flat_truth;
        return r;
    }
    r.gain = pred / amp;
    if (pred < 1e-12) {
        r.reason = .no_target_mode;
        return r;
    }
    r.reason = .complete;
    r.phase_deg = std.math.atan2(a[1] * b[0] - a[0] * b[1], a[0] * b[0] + a[1] * b[1]) * 180 / std.math.pi;
    r.resolved = r.gain.? >= 0.8 and r.gain.? <= 1.2 and @abs(r.phase_deg.?) <= 15;
    return r;
}

test "scorer detects sign, gain, phase, leakage, offsets, flat controls, missing samples and rank loss" {
    const t = std.testing;
    const basis = Basis.init(32);
    const other = Basis.init(19);
    const zero: [256]f64 = @splat(0);
    var a: [256]f64 = undefined;
    var b: [256]f64 = undefined;
    var mask: [256]u8 = @splat(1);
    const truth = Field{ .height = &a, .slope = &zero };
    const pred = Field{ .height = &b, .slope = &zero };
    for (&a, 0..) |*v, i| v.* = 0.05 * basis.cos[i];
    for (&b, a) |*v, x| v.* = x + 3;
    try t.expectApproxEqAbs(0, (try measure(&basis, truth, pred, false)).rms_height.?, 1e-10);
    try t.expectApproxEqAbs(3, (try measure(&basis, truth, pred, true)).rms_height.?, 1e-10);
    for (&b, a) |*v, x| v.* = 2 * x;
    const doubled = try measure(&basis, truth, pred, false);
    try t.expect(!doubled.resolved);
    try t.expectApproxEqAbs(2, doubled.gain.?, 1e-10);
    for (&b, a) |*v, x| v.* = -x;
    try t.expectApproxEqAbs(180, @abs((try measure(&basis, truth, pred, false)).phase_deg.?), 1e-10);
    for (&b, 0..) |*v, i| v.* = a[(i + 1) % 256];
    try t.expectApproxEqAbs(45, (try measure(&basis, truth, pred, false)).phase_deg.?, 1e-10);
    for (&b, a, other.cos) |*v, x, y| v.* = x + 0.02 * y;
    const mixed = try measure(&basis, truth, pred, false);
    try t.expect(mixed.resolved);
    try t.expectApproxEqAbs(0.0002, mixed.leakage.?, 1e-10);
    @memset(&b, 0);
    const miss = try measure(&basis, truth, pred, false);
    try t.expect(miss.reason == .no_target_mode and miss.phase_deg == null and !miss.resolved);
    const fake = try measure(&basis, pred, truth, false);
    try t.expect(fake.gain == null);
    try t.expectApproxEqAbs(0.05 / @sqrt(2.0), fake.rms_height.?, 1e-10);
    try t.expectApproxEqAbs(180, angle(.{ 0, 0, -1 }, .{ 0, 0, 1 }), 1e-10);
    var masked = truth;
    masked.valid = &mask;
    mask[5] = 0;
    try t.expect((try measure(&basis, masked, masked, false)).resolved);
    try t.expect(!(try measure(&basis, truth, masked, false)).resolved);
    @memset(&mask, 0);
    try t.expect((try measure(&basis, truth, masked, false)).rms_height == null);
    mask[0] = 1;
    try t.expect((try measure(&basis, masked, masked, false)).reason == .rank_loss);
    b[0] = std.math.nan(f64);
    try t.expectError(error.NonFinite, measure(&basis, truth, pred, false));
}
