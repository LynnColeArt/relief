//! Projected Jacobi PCG for symmetric positive semidefinite normal equations.
//! A projected true residual verifies convergence before returning a solution.
const std = @import("std");
const geometry = @import("../geometry/gauge.zig");
const Gauge = geometry.Gauge;

pub const Options = struct {
    max_iterations: usize = 2048,
    relative_tolerance: f64 = 1e-9,
    absolute_tolerance: f64 = 1e-13,
};
pub const Summary = struct {
    status: enum { converged, iteration_limit, stagnated, no_information },
    iterations: usize = 0,
    applications: usize = 0,
    residual: f64 = 0,
    initial: f64 = 0,
    components: usize = 0,
    unanchored: usize = 0,
    unconstrained: usize = 0,
    observations: usize = 0,
    pub fn relativeResidual(s: Summary) f64 {
        return if (s.initial == 0) 0 else s.residual / s.initial;
    }
};
pub const Storage = struct {
    x: []f64,
    rhs: []f64,
    diag: []f64,
    r: []f64,
    p: []f64,
    z: []f64,
    ap: []f64,

    pub fn init(alloc: std.mem.Allocator, n: usize) !Storage {
        var result: Storage = undefined;
        inline for (comptime std.meta.fieldNames(Storage)) |name| {
            const v = try alloc.alloc(f64, n);
            @field(result, name) = v;
            @memset(v, 0);
        }
        return result;
    }
};

fn dot(a: []const f64, b: []const f64) !f64 {
    var sum: f64 = 0;
    for (a, b) |u, v| sum += u * v;
    if (!std.math.isFinite(sum)) return error.NumericalBreakdown;
    return sum;
}

fn apply(system: anytype, gauge: Gauge, x: []const f64, out: []f64, s: *Summary) !void {
    system.multiply(x, out);
    s.applications += 1;
    try gauge.project(out);
}

pub fn solve(system: anytype, gauge: Gauge, w: Storage, opt: Options, observations: usize) !Summary {
    var s = Summary{ .status = .converged, .components = gauge.components.len, .observations = observations };
    for (gauge.components) |c| if (!c.anchored) {
        s.unanchored += 1;
    };
    for (w.diag, gauge.labels) |*d, id| {
        if (!std.math.isFinite(d.*) or d.* < 0) return error.NumericalBreakdown;
        if (d.* > 0) d.* = 1 / d.* else if (id != geometry.absent) {
            s.unconstrained += 1;
        }
    }
    try gauge.project(w.rhs);
    @memcpy(w.r, w.rhs);
    s.initial = @sqrt(try dot(w.r, w.r));
    s.residual = s.initial;
    const tolerance = @max(opt.absolute_tolerance, opt.relative_tolerance * s.initial);
    if (s.residual <= tolerance) {
        if (observations == 0 and s.components == s.unanchored) s.status = .no_information;
        return s;
    }
    var last: f64 = 0;
    while (s.iterations < opt.max_iterations) {
        for (w.z, w.r, w.diag) |*z, r, d| z.* = r * d;
        try gauge.project(w.z);
        const rho = try dot(w.r, w.z);
        if (rho <= 0) return error.NonPositiveCurvature;
        const beta = if (last == 0) 0 else rho / last;
        for (w.p, w.z) |*p, z| p.* = z + beta * p.*;
        try gauge.project(w.p);
        try apply(system, gauge, w.p, w.ap, &s);
        const curvature = try dot(w.p, w.ap);
        if (curvature <= 0) return error.NonPositiveCurvature;
        const alpha = rho / curvature;
        var moved = false;
        for (w.x, w.r, w.p, w.ap) |*x, *r, p, ap| {
            const next = x.* + alpha * p;
            if (!std.math.isFinite(next)) return error.NumericalBreakdown;
            moved = moved or next != x.*;
            x.* = next;
            r.* -= alpha * ap;
        }
        s.iterations += 1;
        try gauge.project(w.r);
        s.residual = @sqrt(try dot(w.r, w.r));
        last = rho;
        if (s.residual <= tolerance or !moved or s.iterations == opt.max_iterations) {
            try gauge.project(w.x);
            try apply(system, gauge, w.x, w.ap, &s);
            for (w.r, w.rhs, w.ap) |*r, b, a| r.* = b - a;
            try gauge.project(w.r);
            s.residual = @sqrt(try dot(w.r, w.r));
            if (s.residual <= tolerance) return s;
            if (!moved) {
                s.status = .stagnated;
                return s;
            }
            last = 0;
        }
    }
    s.status = .iteration_limit;
    return s;
}
