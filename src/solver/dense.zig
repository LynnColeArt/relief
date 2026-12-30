//! Scalar reference solver. All raster storage is borrowed or allocated once.
const std = @import("std");
const g = @import("../geometry.zig");
const linear = @import("integrate.zig");
const pcg = @import("pcg.zig");
const disjoint = @import("../plane.zig").disjoint;
const finite = std.math.isFinite;
const Derivative = linear.Derivative;
fn sq(x: f64) f64 {
    return x * x;
}
fn dot(x: []const f64, y: []const f64) f64 {
    var s: f64 = 0;
    for (x, y) |a, b| s += a * b;
    return s;
}
pub const Light = [3]f64;
pub const Model = struct {
    light: Light,
    albedo: f64 = 1,
    reflectance: ?[]const f64 = null,
    pinhole: ?g.perspective.Pinhole = null,
    ambient: f64 = 0,
    power: f64 = 1,
    stencil: linear.Stencil = .forward,
    fn validate(m: Model, d: g.Domain) !void {
        if (!(@abs(dot(&m.light, &m.light) - 1) < 1e-10 and m.albedo >= 0 and m.albedo <= 1 and m.power >= 0 and m.ambient >= 0 and finite(m.power + m.ambient))) return error.InvalidCalibration;
        if (m.stencil == .cubic_periodic and (!d.periodic or d.width < 4 or d.height < 4)) return error.InvalidPeriodicDomain;
    }
};
pub const Sample = struct { normal: g.Normal, value: f64, dx: f64, dy: f64 };
fn shade(m: Model, p: f64, q: f64) Sample {
    return directional(m, p, q, .{ .x = 0, .y = 0 });
}
fn directional(m: Model, p: f64, q: f64, ray: g.perspective.Ray) Sample {
    const z = -1 - ray.x * p - ray.y * q;
    const inv = 1 / @sqrt(z * z + p * p + q * q);
    const n = g.Normal{ .x = p * inv, .y = q * inv, .z = z * inv };
    const l = m.light;
    const c = @max(0, l[0] * n.x + l[1] * n.y + l[2] * n.z);
    const scale = if (c > 0) m.albedo * m.power * inv else 0;
    const a = l[2] - c * n.z;
    return .{
        .normal = n,
        .value = m.albedo * (m.ambient + m.power * c),
        .dx = scale * (l[0] - c * n.x - ray.x * a),
        .dy = scale * (l[1] - c * n.y - ray.y * a),
    };
}
pub const Grid = struct {
    domain: g.Domain,
    cam: g.Camera,
    fn pair(self: Grid, i: usize, s: linear.Stencil) ?[2]Derivative {
        const d = self.domain;
        return .{ Derivative.init(d, i, .x, d.difference(i, .x) orelse return null, 1 / self.cam.pitch_x, s), Derivative.init(d, i, .y, d.difference(i, .y) orelse return null, 1 / self.cam.pitch_y, s) };
    }
    /// Caller validates the model and packed raster once for the whole pass.
    pub fn sample(self: Grid, m: Model, z: []const f64, i: usize) ?Sample {
        const rows = self.pair(i, m.stencil) orelse return null;
        var model = m;
        if (m.reflectance) |rho| model.albedo = rho[i];
        const p = rows[0].value(z);
        const q = rows[1].value(z);
        if (m.pinhole) |cam| return directional(model, p, q, cam.ray(@floatFromInt(i % self.domain.width), @floatFromInt(i / self.domain.width)));
        return shade(model, p, q);
    }
};
pub const Loss = struct { cost: f64, weight: f64 };
fn robust(e: f64, sigma: f64, delta: f64) Loss {
    const u = e / sigma;
    const t = @sqrt(1 + sq(u / delta));
    return .{ .cost = u * u / (t + 1), .weight = 1 / (t * sigma * sigma) };
}
test "calibrated constant slope, inactive clamp and analytic derivatives" {
    const grid = Grid{ .domain = .{ .width = 3, .height = 3 }, .cam = .{ .pitch_x = 2, .pitch_y = 1 } };
    const m = Model{ .light = .{ 0.6, 0, -0.8 }, .albedo = 0.5, .ambient = 0.1 };
    const z = [_]f64{ 0, 1, 2, 0, 1, 2, 0, 1, 2 };
    for (0..9) |i| try std.testing.expectApproxEqAbs(0.05 + 0.55 / @sqrt(1.25), grid.sample(m, &z, i).?.value, 1e-14);
    for ([_]f64{ -1, 0 }) |p| {
        const s = shade(.{ .light = .{ 1, 0, 0 } }, p, 0);
        try std.testing.expect(s.value == 0 and s.dx == 0 and s.dy == 0);
    }
    const a = shade(m, 0.2, -0.3);
    const h = 1e-5;
    const b = shade(m, 0.2 + h, -0.3 - h).value;
    const c = shade(m, 0.2 - h, -0.3 + h).value;
    try std.testing.expectApproxEqAbs(a.dx - a.dy, (b - c) / (2 * h), 1e-9);
    const loss = robust(3, 2, 1);
    try std.testing.expectApproxEqAbs(3 * loss.weight, (robust(3 + h, 2, 1).cost - robust(3 - h, 2, 1).cost) / (2 * h), 1e-9);
}

/// Shift-invariant PSF, clamped at raster boundaries. Geometry cuts do
/// not interrupt light. Omit a row if any positive tap has no radiance.
pub const Tap = struct {
    x: i16,
    y: i16,
    weight: f64,
    fn index(t: Tap, d: g.Domain, i: usize) usize {
        const x: usize = @intCast(std.math.clamp(@as(i128, i % d.width) + t.x, 0, d.width - 1));
        const y: usize = @intCast(std.math.clamp(@as(i128, i / d.width) + t.y, 0, d.height - 1));
        return y * d.width + x;
    }
};
const identity = [_]Tap{.{ .x = 0, .y = 0, .weight = 1 }};
pub const Input = struct {
    model: Model,
    image: []const f64,
    valid: ?[]const u8 = null,
    sigma: f64 = 1,
    noise: ?[]const f64 = null,
    anchors: ?linear.Anchors = null,
    psf: []const Tap = &identity,
};
pub const Options = struct {
    delta: f64 = 0.1,
    eta: f64 = 0.001,
    lambda: f64 = 0.00001,
    damping: f64 = 0.0001,
    tolerance: f64 = 1e-6,
    outer: usize = 100,
    inner: usize = 200,
    halvings: usize = 20,
    /// Retain the general scalar path for differential checks.
    fused: bool = true,
};
pub const Cost = struct {
    data: f64 = 0,
    slope: f64 = 0,
    curvature: f64 = 0,
    anchors: f64 = 0,
    pub fn total(c: Cost) f64 {
        return c.data + c.slope + c.curvature + c.anchors;
    }
};
pub const Report = struct {
    status: enum { converged, iteration_limit, stalled, no_information, numerical_failure } = .iteration_limit,
    initial: Cost = .{},
    cost: Cost = .{},
    gradient: f64 = 0,
    accepted: usize = 0,
    armijo_rejections: usize = 0,
    nonfinite_rejections: usize = 0,
    inner_limits: usize = 0,
    applications: usize = 0,
    iterations: usize = 0,
    observations: usize = 0,
    components: usize = 0,
    unobserved: usize = 0,
    covered: usize = 0,
};
const Buffers = struct {
    z: []f64,
    trial: []f64,
    dx: []f64,
    dy: []f64,
    weight: []f64,
    radiance: []f64,
    residual: []f64,
};
pub fn workspaceBytes(n: usize) !usize {
    return std.math.mul(usize, n, @sizeOf(g.Component) + @sizeOf(usize) + 2 + 8 * (std.meta.fieldNames(Buffers).len + std.meta.fieldNames(pcg.Storage).len));
}
/// All slices live in storage. Results are views until the next solve.
/// Use distinct storage for inputs and starts. No allocations inside solve.
pub const Solver = struct {
    storage: []align(8) u8,
    grid: Grid,
    edges: g.Operator,
    k: g.Operator,
    b: Buffers,
    w: pcg.Storage,
    labels: []usize,
    groups: []g.Component,
    evidence: []u8,
    rows: []u8,
    input: Input = undefined,
    opt: Options = undefined,
    mu: f64 = 0,
    pub fn init(grid: Grid, storage: []align(8) u8) !Solver {
        const edges = try g.Operator.init(.G, grid.cam, grid.domain);
        const k = try g.Operator.init(.K, grid.cam, grid.domain);
        const n = edges.columns;
        if (n == 0) return error.EmptyGrid;
        if (storage.len < try workspaceBytes(n)) return error.ShortBuffer;
        try grid.domain.checkOutput(storage);
        var f = std.heap.FixedBufferAllocator.init(storage);
        const a = f.allocator();
        var b: Buffers = undefined;
        inline for (comptime std.meta.fieldNames(Buffers)) |name| @field(b, name) = try a.alloc(f64, n);
        return .{
            .storage = storage,
            .grid = grid,
            .edges = edges,
            .k = k,
            .b = b,
            .w = try pcg.Storage.init(a, n),
            .groups = try a.alloc(g.Component, n),
            .labels = try a.alloc(usize, n),
            .rows = try a.alloc(u8, n),
            .evidence = try a.alloc(u8, n),
        };
    }
    pub fn heights(s: *const Solver) []const f64 {
        return s.b.z;
    }
    /// Signed prediction minus observation on active rows. Zero elsewhere.
    /// Valid after solve just like heights(). Use rows for observation validity.
    pub fn residuals(s: *const Solver) []const f64 {
        return s.b.residual;
    }
    pub fn measured(s: *const Solver, i: usize) bool {
        return s.labels[i] != g.absent and s.evidence[s.labels[i]] != 0;
    }
    fn setup(s: *Solver, input: Input, opt: Options, start: ?[]const f64, report: *Report) !g.Gauge {
        const n = s.labels.len;
        const d = s.grid.domain;
        try input.model.validate(d);
        try disjoint(s.storage, input.image);
        try disjoint(s.storage, input.psf);
        if (start) |v| try disjoint(s.storage, v);
        if (input.valid) |v| try disjoint(s.storage, v);
        if (input.noise) |v| {
            try disjoint(s.storage, v);
            if (v.len != n) return error.ShapeMismatch;
            for (v) |sigma| if (!(sigma > 0 and finite(sigma))) return error.InvalidParameter;
        }
        if (input.model.reflectance) |rho| {
            try disjoint(s.storage, rho);
            if (rho.len != n) return error.ShapeMismatch;
            for (rho) |v| if (!(v >= 0 and v <= 1)) return error.InvalidCalibration;
        }
        if (input.model.pinhole) |cam| {
            if (d.periodic or !std.meta.eql(try cam.camera(), s.grid.cam)) return error.InvalidCalibration;
        }
        if (input.image.len != n or (input.valid != null and input.valid.?.len != n) or (start != null and start.?.len != n)) return error.ShapeMismatch;
        if (input.anchors) |a| {
            if (a.height.len != n or a.precision.len != n) return error.ShapeMismatch;
            for (a.precision, a.height) |w, h| if (w > 0 and !finite(h)) return error.NonFinite;
        }
        for ([_]f64{ input.sigma, opt.delta, opt.eta, opt.damping, opt.tolerance }) |v| if (!(v > 0 and finite(v))) return error.InvalidParameter;
        if (!(opt.lambda >= 0 and finite(opt.lambda)) or opt.inner == 0 or opt.halvings > 64) return error.InvalidParameter;
        var sum: f64 = 0;
        for (input.psf) |t| {
            if (!(t.weight > 0)) return error.InvalidKernel;
            sum += t.weight;
        }
        if (!(@abs(sum - 1) < 1e-10)) return error.InvalidKernel;
        const gauge = try g.Gauge.initInto(s.edges, null, if (input.anchors) |a| a.precision else null, s.labels, s.groups);
        report.components = gauge.components.len;
        for (gauge.components, 0..) |c, i| s.evidence[i] = @intFromBool(c.anchored);
        @memset(s.rows, 0);
        for (input.image, 0..) |y, i| {
            if (input.valid) |v| if (v[i] == 0) continue;
            var valid = true;
            for (input.psf) |t| if (s.grid.pair(t.index(d, i), input.model.stencil) == null) {
                valid = false;
                break;
            };
            if (!valid) continue;
            if (!finite(y)) return error.NonFinite;
            s.rows[i] = 1;
            report.observations += 1;
            for (input.psf) |t| {
                const j = t.index(d, i);
                const rho = if (input.model.reflectance) |v| v[j] else input.model.albedo;
                if (rho * input.model.power > 0) s.evidence[s.labels[j]] = 1;
            }
        }
        for (gauge.components, 0..) |c, i| {
            if (s.evidence[i] == 0) report.unobserved += 1 else report.covered += c.size;
        }
        s.input = input;
        s.opt = opt;
        s.mu = opt.damping;
        if (start) |h| @memcpy(s.b.z, h) else @memset(s.b.z, 0);
        for (s.b.z, 0..) |*v, i| if (!s.measured(i)) {
            v.* = 0;
        };
        try gauge.project(s.b.z);
        return gauge;
    }
    fn direct(s: *const Solver) bool {
        const kernel = s.input.psf;
        return s.opt.fused and kernel.len == 1 and kernel[0].x == 0 and kernel[0].y == 0 and kernel[0].weight == 1;
    }
    fn gather(s: *const Solver, i: usize) f64 {
        if (s.direct()) return s.b.radiance[i];
        var v: f64 = 0;
        for (s.input.psf) |t| v += t.weight * s.b.radiance[t.index(s.grid.domain, i)];
        return v;
    }
    fn scatter(s: *const Solver, i: usize, v: f64) void {
        if (s.direct()) {
            s.b.radiance[i] += v;
            return;
        }
        for (s.input.psf) |t| s.b.radiance[t.index(s.grid.domain, i)] += t.weight * v;
    }
    fn jvp(s: *const Solver, h: []const f64, out: []f64) void {
        for (s.b.radiance, 0..) |*v, i| {
            const a = s.grid.pair(i, s.input.model.stencil) orelse {
                v.* = 0;
                continue;
            };
            v.* = s.b.dx[i] * a[0].value(h) + s.b.dy[i] * a[1].value(h);
        }
        for (out, 0..) |*v, i| v.* = if (s.rows[i] == 0) 0 else s.gather(i);
    }
    fn transpose(s: *const Solver, x: []const f64, out: []f64) void {
        @memset(s.b.radiance, 0);
        for (x, 0..) |v, i| if (s.rows[i] != 0) {
            s.scatter(i, v);
        };
        for (s.b.radiance, 0..) |v, i| {
            if (v == 0) continue;
            const a = s.grid.pair(i, s.input.model.stencil).?;
            a[0].scatter(s.b.dx[i] * v, out);
            a[1].scatter(s.b.dy[i] * v, out);
        }
    }
    // On a complete periodic grid KᵀK = (GᵀG)², including unequal
    // pitches. Reuse radiance scratch after consuming the Jacobian.
    fn laplacian(s: *const Solver, h: []const f64, tmp: []f64, scale: f64, comptime add: bool) void {
        const d = s.grid.domain;
        const dx = sq(s.edges.factors[0]);
        const dy = sq(s.edges.factors[1]);
        const w = d.width;
        for (0..d.height) |y| {
            const row = y * w;
            const up = if (y == 0) h.len - w else row - w;
            const down = if (y + 1 == d.height) 0 else row + w;
            for (0..w) |x| {
                const i = row + x;
                const left = if (x == 0) i + w - 1 else i - 1;
                const right = if (x + 1 == w) row else i + 1;
                const v = dx * ((h[i] - h[left]) + (h[i] - h[right])) +
                    dy * ((h[i] - h[up + x]) + (h[i] - h[down + x]));
                if (add) tmp[i] += scale * v else tmp[i] = v;
            }
        }
    }
    pub fn multiply(s: *const Solver, h: []const f64, out: []f64) void {
        for (out, h) |*v, x| v.* = s.mu * x;
        if (s.direct()) {
            for (s.b.weight, 0..) |w, i| {
                if (w == 0) continue;
                const a = s.grid.pair(i, s.input.model.stencil).?;
                const x = s.b.dx[i];
                const y = s.b.dy[i];
                const u = w * (x * a[0].value(h) + y * a[1].value(h));
                a[0].scatter(u * x, out);
                a[1].scatter(u * y, out);
            }
        } else {
            const tmp = s.b.residual;
            s.jvp(h, tmp);
            for (tmp, s.b.weight) |*v, w| v.* *= w;
            s.transpose(tmp, out);
        }
        if (s.input.anchors) |a| for (out, h, a.precision) |*v, x, w| {
            v.* += x * w;
        };
        if (s.grid.domain.periodic and s.opt.fused) {
            const tmp = s.b.radiance;
            s.laplacian(h, tmp, 1, false);
            for (out, tmp) |*v, x| v.* += s.opt.eta * x;
            if (s.opt.lambda > 0) s.laplacian(tmp, out, s.opt.lambda, true);
            return;
        }
        linear.penalty(s.edges, s.opt.eta, h, out);
        if (s.opt.lambda != 0) linear.penalty(s.k, s.opt.lambda, h, out);
    }
    fn penalty(op: g.Operator, f: f64, z: []const f64, rhs: ?[]f64) f64 {
        if (f == 0) return 0;
        var cost: f64 = 0;
        var it = op.iterator();
        while (it.next()) |row| {
            const value = row.value(z);
            cost += sq(value);
            if (rhs) |b| row.scatter(-f * value, b);
        }
        return 0.5 * f * cost;
    }
    // Trial evaluation only touches radiance scratch, never the linearization.
    fn evaluate(s: *Solver, z: []const f64, build: bool) Cost {
        var cost = Cost{};
        const b = s.b;
        for (z, 0..) |v, i| {
            if (!finite(v)) return .{ .data = std.math.inf(f64) };
            const a = s.grid.sample(s.input.model, z, i) orelse continue;
            b.radiance[i] = a.value;
            if (build) {
                b.dx[i] = a.dx;
                b.dy[i] = a.dy;
            }
        }
        for (s.rows, 0..) |active, i| {
            if (active == 0) {
                if (build) {
                    b.weight[i] = 0;
                    b.residual[i] = 0;
                }
                continue;
            }
            const e = s.gather(i) - s.input.image[i];
            const r = robust(e, if (s.input.noise) |noise| noise[i] else s.input.sigma, s.opt.delta);
            cost.data += r.cost;
            if (build) {
                b.weight[i] = r.weight;
                b.residual[i] = e;
            }
        }
        const rhs = if (build) s.w.rhs else null;
        if (rhs) |v| {
            @memset(v, 0);
            for (s.w.ap, b.residual, b.weight) |*a, e, w| a.* = -w * e;
            s.transpose(s.w.ap, v);
        }
        cost.slope = penalty(s.edges, s.opt.eta, z, rhs);
        cost.curvature = penalty(s.k, s.opt.lambda, z, rhs);
        if (s.input.anchors) |a| for (a.precision, a.height, z, 0..) |w, t, x, i| {
            if (w == 0) continue;
            cost.anchors += 0.5 * w * sq(x - t);
            if (build) s.w.rhs[i] -= w * (x - t);
        };
        return cost;
    }
    fn prepare(s: *Solver) void {
        const w = s.w;
        @memset(w.x, 0);
        @memset(w.p, 0);
        @memset(w.diag, s.mu);
        // Jensen diagonal majorizer for blur, exact for identity PSF.
        @memset(s.b.radiance, 0);
        for (s.b.weight, 0..) |v, i| if (v > 0) {
            s.scatter(i, v);
        };
        for (s.b.radiance, 0..) |v, i| {
            if (v == 0) continue;
            const a = s.grid.pair(i, s.input.model.stencil).?;
            const x = s.b.dx[i];
            const y = s.b.dy[i];
            a[0].diagonal(v * x * x, w.diag);
            a[1].diagonal(v * y * y, w.diag);
            w.diag[i] += 2 * v * x * y * a[0].c[0] * a[1].c[0];
        }
        if (s.input.anchors) |a| for (w.diag, a.precision) |*v, p| {
            v.* += p;
        };
        linear.penaltyDiagonal(s.edges, s.opt.eta, w.diag);
        if (s.opt.lambda != 0) linear.penaltyDiagonal(s.k, s.opt.lambda, w.diag);
    }
    pub fn solve(s: *Solver, input: Input, opt: Options, start: ?[]const f64) !Report {
        var report = Report{};
        const gauge = try s.setup(input, opt, start, &report);
        var threshold: f64 = 0;
        var step: usize = 0;
        while (true) : (step += 1) {
            report.cost = s.evaluate(s.b.z, true);
            if (!finite(report.cost.total())) return error.NumericalBreakdown;
            try gauge.project(s.w.rhs);
            report.gradient = @sqrt(dot(s.w.rhs, s.w.rhs));
            if (!finite(report.gradient)) return error.NumericalBreakdown;
            if (step == 0) {
                report.initial = report.cost;
                threshold = opt.tolerance * @max(1, report.gradient);
            }
            if (report.covered == 0) {
                report.status = .no_information;
                break;
            }
            if (report.gradient <= threshold) {
                report.status = .converged;
                break;
            }
            if (step >= opt.outer) break;
            s.prepare();
            const inner = pcg.solve(s, gauge, s.w, .{ .relative_tolerance = 1e-5, .absolute_tolerance = 0, .max_iterations = opt.inner }, report.observations) catch |err| switch (err) {
                error.NumericalBreakdown, error.NonPositiveCurvature => {
                    report.status = .numerical_failure;
                    break;
                },
                else => return err,
            };
            report.iterations += inner.iterations;
            report.applications += inner.applications;
            report.inner_limits += @intFromBool(inner.status == .iteration_limit);
            const descent = dot(s.w.rhs, s.w.x);
            var alpha: f64 = 1;
            var accepted = false;
            for (0..opt.halvings + 1) |_| {
                for (s.b.trial, s.b.z, s.w.x) |*t, z, h| t.* = z + alpha * h;
                const value = s.evaluate(s.b.trial, false).total();
                if (!finite(value)) report.nonfinite_rejections += 1 else if (descent > 0 and value < report.cost.total() and value <= report.cost.total() - 1e-4 * alpha * descent) {
                    std.mem.swap([]f64, &s.b.trial, &s.b.z);
                    report.accepted += 1;
                    accepted = true;
                    break;
                } else report.armijo_rejections += 1;
                alpha *= 0.5;
            }
            if (accepted) s.mu = @max(1e-12, s.mu * 0.5) else {
                s.mu *= 10;
                if (s.mu > 1e8) {
                    report.status = .stalled;
                    break;
                }
            }
        }
        return report;
    }
};

test "masked asymmetric optics, gradient sweep, explicit frozen system and acceptance" {
    const t = std.testing;
    const n = 36;
    var mem: [try workspaceBytes(n)]u8 align(8) = undefined;
    var support: [n]u8 = @splat(1);
    support[7] = 0;
    var right: [n]u8 = @splat(1);
    for (0..6) |y| right[y * 6 + 2] = 0;
    const d = g.Domain{ .width = 6, .height = 6, .support = .{ .data = &support, .width = 6, .height = 6, .stride = 6 }, .right = .{ .data = &right, .width = 6, .height = 6, .stride = 6 } };
    var s = try Solver.init(.{ .domain = d, .cam = .{ .pitch_x = 1, .pitch_y = 1 } }, &mem);
    var z: [n]f64 = undefined;
    var h = z;
    var v = z;
    for (0..n) |i| {
        const a: f64 = @floatFromInt(i);
        h[i] = @cos(a);
        v[i] = @sin(a);
        z[i] = 0.1 * @sin(a * 0.3);
    }
    var mask: [n]u8 = @splat(1);
    mask[9] = 0;
    var weights: [n]f64 = @splat(0);
    weights[3] = 0.5;
    const im = Input{ .model = .{ .light = .{ 0.6, 0, -0.8 } }, .image = &v, .valid = &mask, .sigma = 0.5, .psf = &.{ .{ .x = 0, .y = 0, .weight = 0.75 }, .{ .x = 1, .y = 0, .weight = 0.25 } }, .anchors = .{ .precision = &weights, .height = &v } };
    var info = Report{};
    const gauge = try s.setup(im, .{}, &z, &info);
    try t.expectEqual(2, info.components);
    @memset(s.b.radiance, 0);
    s.b.radiance[3] = 1;
    try t.expectEqual(@as(f64, 0.25), s.gather(2));
    try t.expect(s.rows[9] == 0 and s.rows[6] == 0);
    try gauge.project(&h);
    _ = s.evaluate(&z, true);
    var jh: [n]f64 = undefined;
    var jt: [n]f64 = @splat(0);
    s.jvp(&h, &jh);
    s.transpose(&v, &jt);
    try t.expectApproxEqAbs(dot(&v, &jh), dot(&h, &jt), 1e-11);
    const pred = -dot(s.w.rhs, &h);
    var best: f64 = 1;
    for ([_]f64{ 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7 }) |eps| {
        for (0..n) |i| s.b.trial[i] = z[i] + eps * h[i];
        const plus = s.evaluate(s.b.trial, false).total();
        for (0..n) |i| s.b.trial[i] = z[i] - eps * h[i];
        const minus = s.evaluate(s.b.trial, false).total();
        best = @min(best, @abs((plus - minus) / (2 * eps) - pred) / @abs(pred));
    }
    try t.expect(best < 1e-6);
    var product: [n]f64 = undefined;
    s.multiply(&h, &product);
    // Explicit Jacobian columns and row inner products on the tiny grid.
    for (0..n) |i| {
        var e: [n]f64 = @splat(0);
        e[i] = 1;
        var col: [n]f64 = undefined;
        s.jvp(&e, &col);
        var expected = (s.mu + weights[i]) * h[i];
        for (col, jh, s.b.weight) |a, b, w| expected += a * b * w;
        for ([_]g.Operator{ s.edges, s.k }, [_]f64{ s.opt.eta, s.opt.lambda }) |op, w| {
            var it = op.iterator();
            while (it.next()) |row| expected += w * row.value(&h) * row.value(&e);
        }
        try t.expectApproxEqAbs(expected, product[i], 1e-10);
    }
    const r = try s.solve(im, .{ .outer = 3 }, &z);
    try t.expect(r.accepted > 0 and r.cost.total() < r.initial.total() and r.status == .iteration_limit);
    var isolated = im;
    isolated.anchors = null;
    isolated.psf = &identity;
    for (&mask, 0..) |*b, i| b.* = @intFromBool(i % 6 < 3);
    const a = try s.solve(isolated, .{ .outer = 0 }, &z);
    try t.expect(a.unobserved == 1 and !s.measured(3) and s.heights()[3] == 0);
    @memset(&mask, 0);
    try t.expect((try s.solve(isolated, .{}, null)).status == .no_information);
}

test "pinhole log-depth Jacobian with varying albedo and off-axis rays" {
    const pin = g.perspective.Pinhole{ .fx = 10, .fy = 8, .cx = 1.5, .cy = 1.5 };
    const grid = Grid{ .cam = try pin.camera(), .domain = .{ .width = 4, .height = 4 } };
    const rho = [_]f64{ 0.4, 0.5, 0.6, 0.7, 0.4, 0.5, 0.6, 0.7, 0.4, 0.5, 0.6, 0.7, 0.4, 0.5, 0.6, 0.7 };
    const m = Model{ .light = .{ 0.6, 0, -0.8 }, .pinhole = pin, .reflectance = &rho };
    var z = [_]f64{ 0, 0.02, 0.04, 0.06, 0, 0.02, 0.04, 0.06, 0, 0.02, 0.04, 0.06, 0, 0.02, 0.04, 0.06 };
    const a = grid.sample(m, &z, 0).?;
    const h = 1e-6;
    z[1] += h;
    const b = grid.sample(m, &z, 0).?;
    z[1] -= 2 * h;
    const c = grid.sample(m, &z, 0).?;
    try std.testing.expectApproxEqAbs(a.dx * 10, (b.value - c.value) / (2 * h), 1e-8);
    z[1] += h;
    for (&z) |*v| v.* += 3;
    try std.testing.expectApproxEqAbs(a.value, grid.sample(m, &z, 0).?.value, 1e-13);
}

test "fused operator agrees with generic transpose and anisotropic K rows" {
    const n = 35;
    var mem: [try workspaceBytes(n)]u8 align(8) = undefined;
    var s = try Solver.init(.{ .domain = .{ .width = 7, .height = 5, .periodic = true }, .cam = .{ .pitch_x = 0.4, .pitch_y = 1.3 } }, &mem);
    var h: [n]f64 = undefined;
    for (&h, 0..) |*v, i| v.* = @sin(@as(f64, @floatFromInt(i)));
    var a: [n]f64 = undefined;
    var b: [n]f64 = undefined;
    for (std.enums.values(linear.Stencil)) |stencil| {
        var r = Report{};
        _ = try s.setup(.{ .image = &h, .model = .{ .light = .{ 0.6, 0, -0.8 }, .stencil = stencil } }, .{ .lambda = 0.4 }, &h, &r);
        _ = s.evaluate(s.b.z, true);
        s.multiply(&h, &a);
        s.opt.fused = false;
        s.multiply(&h, &b);
        for (a, b) |v, u| try std.testing.expectApproxEqAbs(v, u, 1e-11);
    }
}

test "bounded workspace, inactive albedo, and rejected trials preserve accepted field" {
    const t = std.testing;
    const n = 9;
    var mem: [try workspaceBytes(n)]u8 align(8) = undefined;
    const grid = Grid{ .cam = .{ .pitch_x = 1, .pitch_y = 1 }, .domain = .{ .width = 3, .height = 3 } };
    try t.expectError(error.ShortBuffer, Solver.init(grid, mem[0 .. mem.len - 1]));
    var s = try Solver.init(grid, &mem);
    const image: [n]f64 = @splat(0.5);
    var input = Input{ .image = &image, .model = .{ .light = .{ 0, 0, -1 }, .albedo = 0 } };
    const blank = try s.solve(input, .{}, null);
    try t.expect(blank.status == .no_information and blank.covered == 0);
    input.model.albedo = 1;
    try t.expectError(error.OverlappingBuffers, s.solve(input, .{}, s.heights()));
    const small = [_]f64{ 0, 0.01, 0, 0, 0.01, 0, 0, 0.01, 0 };
    const a = try s.solve(input, .{ .outer = 0 }, &small);
    const saved = s.heights()[0..9].*;
    const b = try s.solve(input, .{ .outer = 1, .halvings = 0, .eta = 1e-8, .damping = 1e-9 }, &small);
    try t.expect(b.armijo_rejections == 1 and b.accepted == 0);
    try t.expectEqualSlices(f64, &saved, s.heights());
    try t.expectEqual(a.initial.data, b.cost.data);
}
