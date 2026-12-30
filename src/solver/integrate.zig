//! Shared normal equations for measured slopes and linearized diffuse radiance.
const std = @import("std");
const g = @import("../geometry.zig");
const plane = @import("../plane.zig");
const pcg = @import("pcg.zig");
pub const Options = pcg.Options;
pub const Summary = pcg.Summary;

pub const Stencil = enum { forward, cubic_periodic };
pub const Anchors = struct { precision: []const f64, height: []const f64 };
pub const MeasuredNormals = struct {
    x: g.Height,
    y: g.Height,
    z: g.Height,
    valid: ?g.Mask = null,
    weights: ?g.Height = null,
    anchors: ?Anchors = null,
    min_cosine: f64 = 1e-6,
    stencil: Stencil = .forward,
};
pub const Image = struct {
    intensity: g.Height,
    /// Unit vector pointing from surface to source, in camera coordinates.
    light: [3]f64,
    albedo: f64,
    power: f64 = 1,
    ambient: f64 = 0,
    weights: ?g.Height = null,
    reference: g.Slope = .{ .x = 0, .y = 0 },
    /// Packed relief relative to the reference plane. Penalize corrections
    /// to this prior, preserving its mean on each connected component.
    prior: ?[]const f64 = null,
    eta: f64 = 1e-4,
    lambda: f64 = 1e-5,
    stencil: Stencil = .forward,
};
pub const Problem = union(enum) { normals: MeasuredNormals, image: Image };
pub const Requirements = struct { bytes: usize, solver: usize, weights: usize, topology: usize, alignment: usize };

pub fn workspaceRequirements(width: usize, height: usize) !Requirements {
    const n = try std.math.mul(usize, width, height);
    const solver = @sizeOf(f64) * std.meta.fieldNames(pcg.Storage).len;
    const topology = @sizeOf(usize) + @sizeOf(g.Component);
    const weights = 2 * @sizeOf(f64);
    const bytes = try std.math.mul(usize, n, solver + topology + weights);
    return .{ .bytes = bytes, .solver = n * solver, .weights = n * weights, .topology = n * topology, .alignment = @alignOf(f64) };
}

fn finite(v: f64) bool {
    return std.math.isFinite(v);
}
fn check(v: anytype, output: []f64, scratch: []u8) !void {
    try plane.disjoint(v, output);
    try plane.disjoint(v, scratch);
}
fn field(dom: g.Domain, v: anytype, output: []f64, scratch: []u8) !void {
    try dom.checkShape(v);
    try check(v.data, output, scratch);
}
fn at(v: anytype, i: usize) @TypeOf(v.data[0]) {
    return v.row(i / v.width)[i % v.width];
}
fn weight(weights: ?g.Height, i: usize) f64 {
    return if (weights) |v| at(v, i) else 1;
}

const Response = struct {
    base: f64 = 0,
    x: f64 = 0,
    y: f64 = 0,
    fn init(im: Image) !Response {
        const p = im.reference;
        const l = im.light;
        if (!finite(p.x) or !finite(p.y) or !finite(im.albedo) or im.albedo < 0 or im.albedo > 1 or
            !finite(im.power) or im.power < 0 or !finite(im.ambient) or im.ambient < 0 or
            !(@abs(l[0] * l[0] + l[1] * l[1] + l[2] * l[2] - 1) < 1e-10)) return error.InvalidCalibration;
        if (!finite(im.eta) or im.eta <= 0 or !finite(im.lambda) or im.lambda < 0) return error.InvalidPenalty;
        const normal = @import("../geometry/camera.zig").fromSlopes(p.x, p.y);
        const cosine = normal.x * l[0] + normal.y * l[1] + normal.z * l[2];
        const a = if (cosine > 0) im.albedo * im.power * (-normal.z) else 0;
        const out = Response{ .base = im.albedo * (im.ambient + im.power * @max(0, cosine)), .x = a * (l[0] - cosine * normal.x), .y = a * (l[1] - cosine * normal.y) };
        if (!finite(out.base) or !finite(out.x) or !finite(out.y)) return error.InvalidCalibration;
        return out;
    }
};

// The first tap is always the measurement site. The two axis rows
// intersect only there, so the image diagonal needs one cross term.
pub const Derivative = struct {
    ids: [4]usize,
    c: [4]f64,
    pub fn init(dom: g.Domain, i: usize, axis: g.Axis, edge: [2]usize, scale: f64, scheme: Stencil) Derivative {
        if (scheme == .forward) {
            const d = if (edge[0] == i) scale else -scale;
            return .{ .ids = .{ i, if (edge[0] == i) edge[1] else edge[0], i, i }, .c = .{ -d, d, 0, 0 } };
        }
        const step = if (axis == .x) @as(usize, 1) else dom.width;
        const len = if (axis == .x) dom.width else dom.height;
        const prev = if ((i / step) % len == 0) i + (len - 1) * step else i - step;
        return .{ .ids = .{ i, prev, edge[1], dom.next(edge[1], axis).? }, .c = .{ -scale / 2, -scale / 3, scale, -scale / 6 } };
    }
    pub fn value(self: Derivative, z: []const f64) f64 {
        const center = z[self.ids[0]];
        var sum = self.c[1] * (z[self.ids[1]] - center);
        if (self.c[2] != 0) sum += self.c[2] * (z[self.ids[2]] - center) + self.c[3] * (z[self.ids[3]] - center);
        return sum;
    }
    pub fn scatter(self: Derivative, v: f64, out: []f64) void {
        out[self.ids[0]] += self.c[0] * v;
        out[self.ids[1]] += self.c[1] * v;
        if (self.c[2] != 0) inline for (2..4) |j| {
            out[self.ids[j]] += self.c[j] * v;
        };
    }
    pub fn diagonal(self: Derivative, w: f64, diag: []f64) void {
        for (self.ids, self.c) |j, c| diag[j] += w * c * c;
    }
};

const System = struct {
    d: g.Operator,
    edges: g.Operator,
    curvature: ?g.Operator = null,
    response: Response = .{},
    weights: []f64,
    scheme: Stencil,
    anchors: ?Anchors = null,
    image: ?Image = null,

    fn gradient(self: System, row: g.Row) Derivative {
        return Derivative.init(self.d.domain, row.site, if (row.term == .x) .x else .y, row.indices[0..2].*, row.scale, self.scheme);
    }

    fn directional(self: System, i: usize) ?[2]Derivative {
        const dom = self.d.domain;
        const x = dom.difference(i, .x) orelse return null;
        const y = dom.difference(i, .y) orelse return null;
        return .{
            Derivative.init(dom, i, .x, x, self.d.factors[0] * self.response.x, self.scheme),
            Derivative.init(dom, i, .y, y, self.d.factors[1] * self.response.y, self.scheme),
        };
    }

    fn normalRows(self: System, input: MeasuredNormals, w: pcg.Storage) !usize {
        var it = self.d.iterator();
        var obs: usize = 0;
        var site: ?usize = null;
        var precision: f64 = 0;
        var slope: g.Slope = .{ .x = 0, .y = 0 };
        for (self.weights) |*v| {
            const row = it.next().?;
            const i = row.site;
            if (site != i) {
                site = i;
                precision = weight(input.weights, i);
                if (input.valid) |valid| if (at(valid, i) == 0) {
                    precision = 0;
                };
                if (precision > 0) {
                    const normal = g.Normal{ .x = at(input.x, i), .y = at(input.y, i), .z = at(input.z, i) };
                    slope = try normal.slopes(input.min_cosine);
                    obs += 1;
                } else if (self.scheme == .cubic_periodic) return error.IncompletePeriodicData;
            }
            v.* = precision;
            if (precision == 0) continue;
            const diff = self.gradient(row);
            diff.scatter(precision * if (row.term == .x) slope.x else slope.y, w.rhs);
            diff.diagonal(precision, w.diag);
        }
        if (self.anchors) |a| for (a.precision, a.height, w.diag, w.rhs) |b, h, *diag, *rhs| {
            if (b == 0) continue;
            if (!finite(h)) return error.NonFinite;
            diag.* += b;
            rhs.* += b * h;
        };
        return obs;
    }

    fn imageRows(self: System, im: Image, w: pcg.Storage) !usize {
        var obs: usize = 0;
        for (self.weights, 0..) |*v, i| {
            const precision = weight(im.weights, i);
            v.* = 0;
            if (precision == 0) continue;
            const pair = self.directional(i) orelse continue;
            const y = at(im.intensity, i);
            if (!finite(y)) return error.NonFinite;
            if (self.response.x == 0 and self.response.y == 0) continue;
            v.* = precision;
            obs += 1;
            var residual = y - self.response.base;
            if (im.prior) |h| residual -= pair[0].value(h) + pair[1].value(h);
            for (pair) |r| {
                r.scatter(precision * residual, w.rhs);
                r.diagonal(precision, w.diag);
            }
            w.diag[i] += 2 * precision * pair[0].c[0] * pair[1].c[0];
        }
        penaltyDiagonal(self.edges, im.eta, w.diag);
        if (self.curvature) |k| penaltyDiagonal(k, im.lambda, w.diag);
        return obs;
    }

    pub fn multiply(self: System, z: []const f64, out: []f64) void {
        @memset(out, 0);
        if (self.image) |im| {
            for (self.weights, 0..) |v, i| {
                if (v == 0) continue;
                const pair = self.directional(i).?;
                const data = v * (pair[0].value(z) + pair[1].value(z));
                for (pair) |r| r.scatter(data, out);
            }
            penalty(self.edges, im.eta, z, out);
            if (self.curvature) |k| penalty(k, im.lambda, z, out);
        } else {
            var it = self.d.iterator();
            for (self.weights) |v| {
                const row = it.next().?;
                if (v == 0) continue;
                const diff = self.gradient(row);
                diff.scatter(v * diff.value(z), out);
            }
            if (self.anchors) |a| for (a.precision, z, out) |b, u, *o| {
                o.* += b * u;
            };
        }
    }
};

pub fn penalty(op: g.Operator, multiplier: f64, z: []const f64, out: []f64) void {
    var it = op.iterator();
    while (it.next()) |r| r.scatter(multiplier * r.value(z), out);
}
pub fn penaltyDiagonal(op: g.Operator, multiplier: f64, diag: []f64) void {
    var it = op.iterator();
    while (it.next()) |r| {
        const scale = multiplier * r.scale * r.scale;
        for (r.indices[0..r.len()], 0..) |j, k| diag[j] += if (k == 1 and (r.term == .xx or r.term == .yy)) 4 * scale else scale;
    }
}

/// Solve in borrowed storage. Errors leave output untouched. On a limit
/// or stagnation the output is the last finite projected iterate.
pub fn solveInto(cam: g.Camera, dom: g.Domain, problem: Problem, options: Options, out: []f64, scratch: []u8) !Summary {
    const n = try dom.validate();
    try cam.validate();
    if (out.len != n) return error.ShapeMismatch;
    if (!(options.absolute_tolerance >= 0 and finite(options.absolute_tolerance) and options.relative_tolerance >= 0 and options.relative_tolerance < 1))
        return error.InvalidTolerance;
    const req = try workspaceRequirements(dom.width, dom.height);
    if (scratch.len < req.bytes) return error.ShortBuffer;
    if (n != 0 and @intFromPtr(scratch.ptr) % req.alignment != 0) return error.MisalignedWorkspace;
    try plane.disjoint(out, scratch);
    try dom.checkOutput(out);
    try dom.checkOutput(scratch);
    const scheme = switch (problem) {
        inline else => |p| p.stencil,
    };
    if (scheme == .cubic_periodic and (!dom.periodic or dom.width < 4 or dom.height < 4)) return error.InvalidPeriodicDomain;
    const weights = switch (problem) {
        inline else => |p| p.weights,
    };
    if (weights) |v| {
        try field(dom, v, out, scratch);
        if (n > 0) for (0..v.height) |y| for (v.row(y)) |w| {
            if (!finite(w) or w < 0) return error.InvalidWeight;
        };
    }
    switch (problem) {
        .normals => |p| {
            if (!(p.min_cosine >= 0 and p.min_cosine < 1)) return error.InvalidThreshold;
            for ([_]g.Height{ p.x, p.y, p.z }) |v| try field(dom, v, out, scratch);
            if (p.valid) |v| try field(dom, v, out, scratch);
            if (p.anchors) |a| {
                if (a.precision.len != n or a.height.len != n) return error.ShapeMismatch;
                try check(a.precision, out, scratch);
                try check(a.height, out, scratch);
            }
        },
        .image => |p| {
            try field(dom, p.intensity, out, scratch);
            if (p.prior) |h| {
                if (h.len != n) return error.ShapeMismatch;
                try check(h, out, scratch);
                for (h, 0..) |v, i| if (dom.contains(i) and !finite(v)) return error.NonFinite;
            }
            if (dom.periodic and (p.reference.x != 0 or p.reference.y != 0)) return error.NonPeriodicReference;
        },
    }
    var buffer = std.heap.FixedBufferAllocator.init(scratch);
    const alloc = buffer.allocator();
    const work = try pcg.Storage.init(alloc, n);
    const components = try alloc.alloc(g.Component, n);
    const d = try g.Operator.init(.D, cam, dom);
    const edges = if (problem == .image) try g.Operator.init(.G, cam, dom) else d;
    var system = System{ .d = d, .edges = edges, .scheme = scheme, .weights = try alloc.alloc(f64, if (problem == .image) n else d.rows) };
    const labels = try alloc.alloc(usize, n);
    var gauge: g.Gauge = undefined;
    var observations: usize = undefined;
    switch (problem) {
        .normals => |p| {
            system.anchors = p.anchors;
            observations = try system.normalRows(p, work);
            gauge = try g.Gauge.initInto(d, system.weights, if (p.anchors) |a| a.precision else null, labels, components);
        },
        .image => |p| {
            system.image = p;
            system.response = try Response.init(p);
            if (p.lambda != 0) system.curvature = try g.Operator.init(.K, cam, dom);
            observations = try system.imageRows(p, work);
            gauge = try g.Gauge.initInto(edges, null, null, labels, components);
        },
    }
    const summary = try pcg.solve(&system, gauge, work, options, observations);
    if (system.image) |im| for (work.x, 0..) |*v, i| {
        if (!dom.contains(i)) continue;
        if (im.prior) |h| v.* += h[i];
        v.* += im.reference.x * cam.pitch_x * @as(f64, @floatFromInt(i % dom.width)) + im.reference.y * cam.pitch_y * @as(f64, @floatFromInt(i / dom.width));
        if (!finite(v.*)) return error.NumericalBreakdown;
    };
    @memcpy(out, work.x);
    return summary;
}

pub fn integrateInto(cam: g.Camera, dom: g.Domain, input: MeasuredNormals, options: Options, out: []f64, scratch: []u8) !Summary {
    return solveInto(cam, dom, .{ .normals = input }, options, out, scratch);
}

pub fn linearInto(cam: g.Camera, dom: g.Domain, input: Image, options: Options, out: []f64, scratch: []u8) !Summary {
    return solveInto(cam, dom, .{ .image = input }, options, out, scratch);
}
