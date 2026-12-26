//! Sequential point-depth design for a mixture of geometric hypotheses.
//! The caller owns inference. Supply updated predictive moments after
//! each observation. Without a depth datum, center each field separately.
const std = @import("std");

pub const Choice = struct {
    site: usize,
    between: f64,
    within: f64,

    pub fn variance(self: Choice) f64 {
        return self.between + self.within;
    }
};

/// Hypothesis-major packed means and marginal variances. Each hypothesis
/// has taken.len sites. Weights may be unnormalized. Equal measurement
/// noise is assumed at all available sites. Ties use the first raster site.
pub fn next(weights: []const f64, means: []const f64, variances: []const f64, taken: []const u8) !?Choice {
    const n = taken.len;
    const size = try std.math.mul(usize, weights.len, n);
    if (means.len != size or variances.len != size) return error.ShapeMismatch;
    var total: f64 = 0;
    for (weights) |w| {
        if (!(w >= 0 and std.math.isFinite(w))) return error.InvalidWeights;
        total += w;
    }
    if (!(total > 0 and std.math.isFinite(total))) return error.InvalidWeights;

    var best: ?Choice = null;
    for (taken, 0..) |used, i| {
        if (used != 0) continue;
        var choice = Choice{ .site = i, .between = 0, .within = 0 };
        var mean: f64 = 0;
        var mass: f64 = 0;
        for (weights, 0..) |w, h| {
            if (w == 0) continue;
            const j = h * n + i;
            const v = variances[j];
            const m = means[j];
            if (!(v >= 0 and std.math.isFinite(v) and std.math.isFinite(m))) return error.InvalidPrediction;
            // Weighted Welford accumulation avoids subtracting large raw moments.
            const delta = m - mean;
            const fraction = w / (mass + w);
            choice.between += (mass / total) * fraction * delta * delta;
            choice.within += (w / total) * v;
            mean += fraction * delta;
            mass += w;
        }
        if (!std.math.isFinite(choice.variance())) return error.InvalidPrediction;
        if (best == null or choice.variance() > best.?.variance()) best = choice;
    }
    return best;
}

test "disagreement gives way to local uncertainty as a branch is ruled out" {
    const t = std.testing;
    const m = [_]f64{ 100000001, 0, 100000005, 0 };
    const v = [_]f64{ 0, 2, 0, 2 };
    const a = (try next(&.{ 1, 3 }, &m, &v, &.{ 0, 0 })).?;
    try t.expectEqual(0, a.site);
    try t.expectApproxEqAbs(3, a.between, 1e-12);
    try t.expectEqual(1, (try next(&.{ 1, 0 }, &m, &v, &.{ 0, 0 })).?.site);
    try t.expectEqual(0, (try next(&.{ 1, 0 }, &m, &v, &.{ 0, 1 })).?.site);
    try t.expect(try next(&.{ 1, 3 }, &m, &v, &.{ 1, 1 }) == null);
}

test "reject invalid predictive moments and dimensions" {
    const t = std.testing;
    try t.expectError(error.InvalidWeights, next(&.{0}, &.{1}, &.{0}, &.{0}));
    try t.expectError(error.InvalidPrediction, next(&.{1}, &.{1}, &.{-1}, &.{0}));
    try t.expectError(error.InvalidPrediction, next(&.{1}, &.{std.math.nan(f64)}, &.{0}, &.{0}));
    try t.expectError(error.ShapeMismatch, next(&.{1}, &.{}, &.{0}, &.{0}));
}

/// Local least-squares reduction from adding a pair of basis functions.
/// Pass the residual (observed minus predicted) and two image Jacobian
/// columns. Reject unidentifiable pairs before the nonlinear refit.
pub const Proposal = struct {
    coefficients: [2]f64,
    reduction: f64,
};

pub fn propose(residual: []const f64, a: []const f64, b: []const f64) !?Proposal {
    if (a.len != residual.len or b.len != residual.len) return error.ShapeMismatch;
    var aa: f64 = 0;
    var ab: f64 = 0;
    var bb: f64 = 0;
    var ar: f64 = 0;
    var br: f64 = 0;
    for (residual, a, b) |r, x, y| {
        aa += x * x;
        ab += x * y;
        bb += y * y;
        ar += x * r;
        br += y * r;
    }
    const det = aa * bb - ab * ab;
    if (!std.math.isFinite(det) or !std.math.isFinite(ar) or !std.math.isFinite(br)) return error.InvalidPrediction;
    if (det <= 1e-12 * aa * bb) return null;
    const u = (ar * bb - br * ab) / det;
    const v = (br * aa - ar * ab) / det;
    const reduction = ar * u + br * v;
    if (!std.math.isFinite(reduction)) return error.InvalidPrediction;
    return .{ .coefficients = .{ u, v }, .reduction = @max(0, reduction) };
}

test "residual gain handles correlated columns and rejects singular pairs" {
    const t = std.testing;
    const a = [_]f64{ 1, 1, 0 };
    const b = [_]f64{ 0, 1, 0 };
    const r = [_]f64{ 2, -1, 7 };
    const fit = (try propose(&r, &a, &b)).?;
    try t.expectEqualSlices(f64, &.{ 2, -3 }, &fit.coefficients);
    try t.expectEqual(5.0, fit.reduction);
    try t.expect(try propose(&r, &a, &a) == null);
    try t.expectError(error.ShapeMismatch, propose(&r, &a, &.{}));
    try t.expectError(error.InvalidPrediction, propose(&.{std.math.nan(f64)}, &.{1}, &.{0}));
}

/// Conditional fit of two new coefficients after projecting out the
/// existing model and its offset. Inputs are noise-whitened sufficient
/// statistics. Symmetric matrices are packed as (xx, xy, yy).
pub const Evidence = struct {
    mean: [2]f64,
    covariance: [3]f64,
    log_bayes_factor: f64,
};

pub fn evidence(gram: [3]f64, rhs: [2]f64, prior_variance: f64) !Evidence {
    const xx, const xy, const yy = gram;
    if (!(prior_variance > 0 and std.math.isFinite(prior_variance))) return error.InvalidPrior;
    if (!(xx >= 0 and yy >= 0 and @abs(xy) <= @sqrt(xx) * @sqrt(yy) * (1 + 1e-10))) return error.InvalidGram;
    const precision = 1 / prior_variance;
    const a = xx + precision;
    const b = yy + precision;
    const det = a * b - xy * xy;
    if (!(det > 0 and std.math.isFinite(det))) return error.InvalidGram;
    const u = (b * rhs[0] - xy * rhs[1]) / det;
    const v = (a * rhs[1] - xy * rhs[0]) / det;
    const log_bf = 0.5 * (u * rhs[0] + v * rhs[1] - @log(det)) - @log(prior_variance);
    if (!std.math.isFinite(log_bf)) return error.InvalidPrediction;
    return .{ .mean = .{ u, v }, .covariance = .{ b / det, -xy / det, a / det }, .log_bayes_factor = log_bf };
}

test "marginal evidence penalizes extra dimensions and respects a null direction" {
    const t = std.testing;
    const fit = try evidence(.{ 3, 0, 0 }, .{ 4, 0 }, 1);
    try t.expectEqualSlices(f64, &.{ 1, 0 }, &fit.mean);
    try t.expectEqualSlices(f64, &.{ 0.25, 0, 1 }, &fit.covariance);
    try t.expectApproxEqAbs(2 - @log(@as(f64, 2)), fit.log_bayes_factor, 1e-12);
    try t.expectApproxEqAbs(0, (try evidence(.{ 0, 0, 0 }, .{ 0, 0 }, 0.01)).log_bayes_factor, 1e-12);
    try t.expectError(error.InvalidPrior, evidence(.{ 1, 0, 1 }, .{ 1, 1 }, 0));
    try t.expectError(error.InvalidGram, evidence(.{ 1, 2, 1 }, .{ 1, 1 }, 1));
}
