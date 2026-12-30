//! Local diffuse quadratic hypotheses. Identity optics, independent samples.
//! No scene frequencies, starting geometry, or heap allocation.
const std = @import("std");
const g = @import("../geometry.zig");
const qr = @import("qr.zig");
const Vec = qr.Vec;
const Sample = struct { x: f64, y: f64, value: f64, w: f64 };
pub const Workspace = struct {
    samples: [qr.capacity]Sample,
    validation: [81]Sample,
    qr: qr.Work,
};
pub const Window = enum(u8) { small = 9, medium = 17, large = 33 };
pub const Exposure = struct {
    intensity: g.Height,
    light: [3]f64,
    albedo: f64,
    /// Optional Tikhonov weight on center slopes and scaled curvature.
    penalty: f64 = 0,
    max_iterations: usize = 16,
};
pub const Fit = struct {
    slope: g.Slope,
    /// Physical xx, xy, yy, in inverse length.
    hessian: [3]f64,
    support: usize,
    effective_support: f64,
    residual: f64,
    validation: f64,
    rank: usize,
    ratio: f64,
    iterations: usize,
    pub fn at(self: Fit, x: f64, y: f64) g.Slope {
        return .{ .x = self.slope.x + self.hessian[0] * x + self.hessian[1] * y, .y = self.slope.y + self.hessian[1] * x + self.hessian[2] * y };
    }
    pub fn score(self: Fit) f64 {
        return self.validation * (1 + 0.001 / @max(self.ratio, 1e-9));
    }
};
pub const Pair = struct {
    fits: [2]Fit,
    pub fn best(self: Pair) Fit {
        return self.fits[@intFromBool(self.fits[1].score() < self.fits[0].score())];
    }
    pub fn ambiguous(self: Pair) bool {
        const a = self.best();
        const b = self.fits[@intFromBool(self.fits[1].score() >= self.fits[0].score())];
        return a.rank < 5 or (b.validation <= 1.05 * a.validation + 1e-10 and
            (!agree(a.slope, b.slope, 0.01) or opposite(a.hessian, b.hessian)));
    }
};
fn opposite(a: [3]f64, b: [3]f64) bool {
    return a[0] * b[0] + 2 * a[1] * b[1] + a[2] * b[2] < -1e-12;
}
/// Require componentwise sign agreement outside the slope deadband.
pub fn agree(a: g.Slope, b: g.Slope, tol: f64) bool {
    return !((a.x > tol and b.x < -tol) or (b.x > tol and a.x < -tol) or
        (a.y > tol and b.y < -tol) or (b.y > tol and a.y < -tol));
}

fn sq(x: f64) f64 {
    return x * x;
}
fn evaluate(samples: []const Sample, l: [3]f64, v: Vec, work: ?*qr.Work) f64 {
    var sum: f64 = 0;
    for (samples, 0..) |s, i| {
        const p = v[0] + v[2] * s.x + v[3] * s.y;
        const q = v[1] + v[3] * s.x + v[4] * s.y;
        const inv = 1 / @sqrt(1 + p * p + q * q);
        const f = @max(0, (p * l[0] + q * l[1] - l[2]) * inv);
        const e = (s.value - f) * s.w;
        sum += e * e;
        if (work) |w| {
            const a = if (f > 0) (l[0] - p * inv * f) * inv * s.w else 0;
            const b = if (f > 0) (l[1] - q * inv * f) * inv * s.w else 0;
            const row = [6]f64{ a, b, a * s.x, a * s.y + b * s.x, b * s.y, e };
            inline for (row, 0..) |u, j| w.columns[j][i] = u;
        }
    }
    return sum;
}

const Data = struct {
    train: []const Sample,
    valid: []const Sample,
    l: [3]f64,
    radius: f64,
    mass: f64,
    effective: f64,
    penalty: f64,
    max_iterations: usize,

    // Isotropic Gaussian neighborhood with standard deviation R/3.
    // Expected squared slope is |g|² + ||R H||²_F / 9.
    fn objective(d: Data, v: Vec, work: ?*qr.Work) f64 {
        var cost = evaluate(d.train, d.l, v, work);
        if (d.penalty == 0) return cost;
        const scale = @sqrt(d.mass * d.penalty);
        const factors = Vec{ scale, scale, scale / 3, @sqrt(2.0) * scale / 3, scale / 3 };
        for (factors, 0..) |a, i| {
            cost += sq(a * v[i]);
            if (work) |w| {
                const k = d.train.len + i;
                for (0..5) |j| w.columns[j][k] = if (i == j) a else 0;
                w.columns[5][k] = -a * v[i];
            }
        }
        return cost;
    }
    fn fit(d: Data, w: *qr.Work, sign: f64) !Fit {
        var v = Vec{ 0, 0, 0.35 * sign, 0, 0.35 * sign };
        var mu = 1e-4 * d.mass;
        var iterations: usize = 0;
        while (iterations < d.max_iterations) {
            const loss = d.objective(v, w);
            if (loss <= 1e-26 * d.mass) break;
            w.factor(d.train.len + @as(usize, if (d.penalty > 0) 5 else 0), mu);
            const step = w.solve();
            var trial = v;
            var size: f64 = 0;
            for (&trial, step) |*x, s| {
                x.* += s;
                size += s * s;
            }
            iterations += 1;
            if (size < 1e-20) break;
            const next = d.objective(trial, null);
            if (next < loss) {
                v = trial;
                mu = @max(mu * 0.25, 1e-14 * d.mass);
                if (loss - next <= 1e-10 * loss) break;
            } else mu *= 10;
        }
        const residual = evaluate(d.train, d.l, v, w);
        w.factor(d.train.len, 0);
        const diag = w.diagnostics();
        const validation = evaluate(d.valid, d.l, v, null);
        if (!std.math.isFinite(residual) or !std.math.isFinite(validation)) return error.NumericalBreakdown;
        for (v[2..]) |u| if (!std.math.isFinite(u / d.radius)) return error.NumericalBreakdown;
        return .{
            .slope = .{ .x = v[0], .y = v[1] },
            .hessian = .{ v[2] / d.radius, v[3] / d.radius, v[4] / d.radius },
            .support = d.train.len,
            .effective_support = d.effective,
            .residual = @sqrt(residual / d.mass),
            .validation = @sqrt(validation / float(d.valid.len)),
            .rank = diag.rank,
            .ratio = diag.ratio,
            .iterations = iterations,
        };
    }
};
fn float(x: anytype) f64 {
    return @floatFromInt(x);
}
fn coordinate(c: usize, offset: i32, len: usize, periodic: bool) ?usize {
    const v = @as(i128, c) + offset;
    if (periodic) return @intCast(@mod(v, @as(i128, len)));
    if (v < 0 or v >= len) return null;
    return @intCast(v);
}

/// A null result denotes insufficient support or a crossing of a cut.
/// Periodic footprints contain each physical observation at most once.
pub fn fitAt(cam: g.Camera, dom: g.Domain, im: Exposure, center: usize, window: Window, w: *Workspace) !?Pair {
    try cam.validate();
    if (center >= try dom.validate()) return error.OutOfBounds;
    try dom.checkShape(im.intensity);
    const l = im.light;
    if (!(@abs(sq(l[0]) + sq(l[1]) + sq(l[2]) - 1) < 1e-10 and im.albedo > 0 and im.albedo <= 1)) return error.InvalidCalibration;
    if (!(im.penalty >= 0 and std.math.isFinite(im.penalty * qr.capacity))) return error.InvalidPenalty;
    if (im.max_iterations == 0) return error.InvalidBudget;
    const r: i32 = @intFromEnum(window) / 2;
    const radius = float(r) * @max(cam.pitch_x, cam.pitch_y);
    if (!std.math.isFinite(radius) or !std.math.isFinite(1 / radius)) return error.InvalidPitch;
    const rx: i32 = if (dom.periodic) @intCast(@min(dom.width / 2, @as(usize, @intCast(r)))) else r;
    const ry: i32 = if (dom.periodic) @intCast(@min(dom.height / 2, @as(usize, @intCast(r)))) else r;
    const ex: i32 = if (dom.periodic and 2 * rx == dom.width) rx - 1 else rx;
    const ey: i32 = if (dom.periodic and 2 * ry == dom.height) ry - 1 else ry;
    var n: usize = 0;
    var m: usize = 0;
    var mass: f64 = 0;
    var mass2: f64 = 0;
    var dy = -ry;
    while (dy <= ey) : (dy += 1) {
        const y = coordinate(center / dom.width, dy, dom.height, dom.periodic) orelse continue;
        var dx = -rx;
        while (dx <= ex) : (dx += 1) {
            const x = coordinate(center % dom.width, dx, dom.width, dom.periodic) orelse continue;
            const i = y * dom.width + x;
            if (!dom.contains(i) or (!dom.periodic and
                ((dx < ex and x + 1 < dom.width and dom.next(i, .x) == null) or
                    (dy < ey and y + 1 < dom.height and dom.next(i, .y) == null)))) return null;
            const value = im.intensity.row(y)[x];
            if (!(value >= 0 and std.math.isFinite(value))) return error.InvalidIntensity;
            var s = Sample{ .x = float(dx) * cam.pitch_x / radius, .y = float(dy) * cam.pitch_y / radius, .value = value, .w = 1 };
            // Identical held-out sites across scales. Never fit a wrapped copy.
            if (@abs(dx) <= 4 and @abs(dy) <= 4 and @mod(dx + 2 * dy, 5) == 1) {
                w.validation[m] = s;
                m += 1;
                continue;
            }
            s.w = @exp(-2.25 * (sq(float(dx) / float(r)) + sq(float(dy) / float(r))));
            mass += sq(s.w);
            mass2 += sq(sq(s.w));
            w.samples[n] = s;
            n += 1;
        }
    }
    if (n < 5 or m == 0) return null;
    const data = Data{
        .max_iterations = im.max_iterations,
        .penalty = im.penalty,
        .train = w.samples[0..n],
        .valid = w.validation[0..m],
        .l = .{ l[0] * im.albedo, l[1] * im.albedo, l[2] * im.albedo },
        .radius = radius,
        .mass = mass,
        .effective = mass * mass / mass2,
    };
    return .{ .fits = .{ try data.fit(&w.qr, 1), try data.fit(&w.qr, -1) } };
}

pub const Selection = struct {
    windows: [3]?Pair,
    index: usize,
    pub fn chosen(self: *const Selection) Pair {
        return self.windows[self.index].?;
    }
};
pub fn selectAt(cam: g.Camera, dom: g.Domain, im: Exposure, center: usize, w: *Workspace) !?Selection {
    var out = Selection{ .windows = @splat(null), .index = 0 };
    var found = false;
    for (std.enums.values(Window), 0..) |win, i| {
        const pair = try fitAt(cam, dom, im, center, win, w) orelse continue;
        out.windows[i] = pair;
        if (!found or pair.best().score() < out.chosen().best().score()) out.index = i;
        found = true;
    }
    return if (found) out else null;
}

/// Fuse predictions at the same physical site. Retain the center estimate
/// if any two reliable signed components conflict, independent of order.
pub const Consensus = struct {
    center: g.Slope,
    sum: g.Slope,
    low: g.Slope,
    high: g.Slope,
    count: usize = 1,
    pub fn init(s: g.Slope) Consensus {
        return .{ .center = s, .sum = s, .low = s, .high = s };
    }
    pub fn add(self: *Consensus, s: g.Slope) void {
        self.sum.x += s.x;
        self.sum.y += s.y;
        self.low.x = @min(self.low.x, s.x);
        self.low.y = @min(self.low.y, s.y);
        self.high.x = @max(self.high.x, s.x);
        self.high.y = @max(self.high.y, s.y);
        self.count += 1;
    }
    pub fn conflict(self: Consensus, tol: f64) bool {
        return !agree(self.low, self.high, tol);
    }
    pub fn result(self: Consensus, tol: f64) g.Slope {
        if (self.conflict(tol)) return self.center;
        return .{ .x = self.sum.x / float(self.count), .y = self.sum.y / float(self.count) };
    }
};

test "recover physical curvature, expose frontal twins, rank loss and cuts" {
    const cam = g.Camera{ .pitch_x = 0.5, .pitch_y = 0.75 };
    var dom = g.Domain{ .width = 33, .height = 33 };
    var pixel: [33 * 33]f64 = undefined;
    var w: Workspace = undefined;
    var im = Exposure{ .light = .{ 0.6, 0, -0.8 }, .albedo = 0.7, .intensity = .{ .width = 33, .height = 33, .stride = 33, .data = &pixel } };
    const center = 16 * 33 + 16;
    for ([_]bool{ false, true }) |front| {
        if (front) im.light = .{ 0, 0, -1 };
        for (&pixel, 0..) |*v, i| {
            const x = (float(i % 33) - 16) * cam.pitch_x;
            const y = (float(i / 33) - 16) * cam.pitch_y;
            const p = 0.1 + 0.08 * x - 0.03 * y;
            const q = 0.05 - 0.03 * x + 0.06 * y;
            v.* = 0.7 * (im.light[0] * p - im.light[2]) / @sqrt(1 + p * p + q * q);
        }
        for (std.enums.values(Window)) |win| {
            const pair = (try fitAt(cam, dom, im, center, win, &w)).?;
            const a = pair.best();
            try std.testing.expectEqual(@as(usize, 5), a.rank);
            try std.testing.expect(a.validation < 1e-9);
            if (front) {
                try std.testing.expect(pair.ambiguous());
                try std.testing.expect(opposite(pair.fits[0].hessian, pair.fits[1].hessian));
            } else {
                for ([_]f64{ 0.1, 0.05, 0.08, -0.03, 0.06 }, [_]f64{ a.slope.x, a.slope.y } ++ a.hessian) |expected, actual| try std.testing.expectApproxEqAbs(expected, actual, 1e-7);
            }
        }
    }
    @memset(&pixel, 0.7);
    const flat = (try fitAt(cam, dom, im, center, .small, &w)).?;
    try std.testing.expect(flat.ambiguous());
    var right: [33 * 33]u8 = @splat(1);
    right[center] = 0;
    dom.right = .{ .width = 33, .height = 33, .stride = 33, .data = &right };
    try std.testing.expect(try fitAt(cam, dom, im, center, .small, &w) == null);
    dom.right = null;
    dom.height = 1;
    im.intensity.height = 1;
    const line = (try fitAt(cam, dom, im, 16, .small, &w)).?;
    try std.testing.expect(line.best().rank < 5);
}

test "wrapped validation is independent, each site contributes at most once" {
    var w: Workspace = undefined;
    var field: [1024]f64 = @splat(0.48);
    const dom = g.Domain{ .width = 32, .height = 32, .periodic = true };
    const cam = g.Camera{ .pitch_x = 1, .pitch_y = 1 };
    var im = Exposure{ .intensity = .{ .width = 32, .height = 32, .stride = 32, .data = &field }, .light = .{ 0.6, 0, -0.8 }, .albedo = 0.6, .penalty = 0.009 };
    const a = (try selectAt(cam, dom, im, 0, &w)).?;
    field[1] = 0;
    const b = (try selectAt(cam, dom, im, 0, &w)).?;
    for (a.windows, b.windows, [_]usize{ 81, 289, 1024 }) |u, v, count| {
        const x = u.?.fits[0];
        const y = v.?.fits[0];
        try std.testing.expectEqual(count - 16, x.support);
        try std.testing.expectEqual(x.slope, y.slope);
        try std.testing.expectEqual(x.hessian, y.hessian);
        try std.testing.expect(x.validation < 1e-9 and y.validation > 0.1);
        try std.testing.expect(x.rank < 5);
        try std.testing.expect(x.effective_support > 0 and x.effective_support < float(x.support));
    }
    im.penalty = -1;
    try std.testing.expectError(error.InvalidPenalty, fitAt(cam, dom, im, 0, .small, &w));
    im.penalty = 0;
    field[1] = std.math.nan(f64);
    try std.testing.expectError(error.InvalidIntensity, fitAt(cam, dom, im, 0, .small, &w));
}

test "opposing neighbors cannot cancel unnoticed around a neutral center" {
    var votes = Consensus.init(.{ .x = 0, .y = 0 });
    votes.add(.{ .x = 0.2, .y = 0.4 });
    try std.testing.expectEqual(@as(f64, 0.1), votes.result(0.01).x);
    votes.add(.{ .x = -0.1, .y = 0.4 });
    try std.testing.expect(votes.conflict(0.01));
    try std.testing.expectEqual(votes.center, votes.result(0.01));
}
