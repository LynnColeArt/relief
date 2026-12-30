//! Sparse edits to a zero-near distance field. All planes are row-major.
const std = @import("std");
const Allocator = std.mem.Allocator;
const disjoint = @import("../plane.zig").disjoint;
const t = std.testing;

pub const Anchor = struct { x: usize, y: usize, depth: f32, weight: f32 = 1 };
pub const Occlusion = struct { nearer: u32, farther: u32, gap: f32 = 0.08, weight: f32 = 1 };
pub const Constraints = struct {
    ownership: ?[]const u32 = null,
    foreground: ?[]const f32 = null,
    /// At each pixel bit 0 cuts the edge right, bit 1 the edge down.
    cuts: ?[]const u8 = null,
    anchors: []const Anchor = &.{},
    occlusions: []const Occlusion = &.{},
    radius: f32 = 24,
    model: enum { gaussian, affine } = .gaussian,
};
pub const Diagnostics = struct {
    /// Posterior variance of the edit kernel relative to its prior.
    variance: ?[]f32 = null,
    /// Maximum unsatisfied constraint at an anchor or across an owner.
    residual: ?[]f32 = null,
    /// Support of explicit ordinal constraints on each owner.
    ordering: ?[]f32 = null,
};
pub const Report = struct { max_anchor_error: f32 = 0, max_gap_error: f32 = 0 };
pub const max_anchors = 64;
fn f(i: usize) f32 {
    return @floatFromInt(i);
}
fn unit(x: f32) bool {
    return x >= 0 and x <= 1;
}
fn active(c: Constraints, i: usize) bool {
    return if (c.foreground) |m| m[i] >= 0.5 else true;
}
fn owner(c: Constraints, i: usize) u32 {
    return if (c.ownership) |ids| ids[i] else 0;
}

fn components(a: Allocator, w: usize, c: Constraints, labels: []u32) !void {
    const queue = try a.alloc(u32, labels.len);
    defer a.free(queue);
    @memset(labels, 0);
    var id: u32 = 0;
    for (labels, 0..) |tag, start| {
        if (tag != 0 or !active(c, start)) continue;
        id += 1;
        labels[start] = id;
        queue[0] = @intCast(start);
        var end: usize = 1;
        var head: usize = 0;
        while (head < end) : (head += 1) {
            const i: usize = queue[head];
            for ([_]usize{ if (i % w > 0) i - 1 else i, if (i % w + 1 < w) i + 1 else i, if (i >= w) i - w else i, if (i + w < labels.len) i + w else i }, 0..) |j, dir| {
                if (labels[j] != 0 or !active(c, j) or owner(c, i) != owner(c, j)) continue;
                if (c.cuts) |cuts| if (cuts[@min(i, j)] & @as(u8, if (dir < 2) 1 else 2) != 0) continue;
                labels[j] = id;
                queue[end] = @intCast(j);
                end += 1;
            }
        }
    }
}

fn kernel(x: usize, y: usize, p: Anchor, c: Constraints, w: usize, h: usize) f64 {
    const r = c.radius;
    if (c.model == .affine) {
        const cx = 0.5 * f(w - 1);
        const cy = 0.5 * f(h - 1);
        const ux: f64 = (f(x) - cx) / r;
        const uy: f64 = (f(y) - cy) / r;
        return 1 + ux * ((f(p.x) - cx) / r) + uy * ((f(p.y) - cy) / r);
    }
    const dx = (f(x) - f(p.x)) / r;
    const dy = (f(y) - f(p.y)) / r;
    return @exp(-0.5 * @as(f64, dx * dx + dy * dy));
}
const Vector = [max_anchors]f64;
// Cholesky solve. The whitened basis gives both the correction and
// reduction in variance, without forming an inverse.
fn condition(w: usize, c: Constraints, labels: []const u32, prior: []const f32, out: []f32, variance: ?[]f32) !void {
    const h = prior.len / w;
    var l: [max_anchors]Vector = undefined;
    var b: Vector = undefined;
    for (c.anchors, 0..) |p, i| {
        const at = p.y * w + p.x;
        var rhs: f64 = p.depth - prior[at];
        for (c.anchors[0 .. i + 1], 0..) |q, j| {
            var v: f64 = if (labels[at] == labels[q.y * w + q.x]) kernel(p.x, p.y, q, c, w, h) else 0;
            for (0..j) |k| v -= l[i][k] * l[j][k];
            if (i == j) {
                v += 0.01 / @as(f64, p.weight);
                if (!(v > 0)) return error.Singular;
                l[i][i] = @sqrt(v);
                b[i] = rhs / l[i][i];
            } else {
                l[i][j] = v / l[j][j];
                rhs -= l[i][j] * b[j];
            }
        }
    }
    for (labels, 0..) |tag, at| {
        if (tag == 0) continue;
        var u: Vector = undefined;
        var dz: f64 = 0;
        const diagonal = if (c.model == .affine) kernel(at % w, at / w, .{ .x = at % w, .y = at / w, .depth = 0 }, c, w, h) else 1;
        var remaining: f64 = diagonal;
        for (c.anchors, 0..) |p, i| {
            if (tag != labels[p.y * w + p.x]) {
                u[i] = 0;
                continue;
            }
            var v = kernel(at % w, at / w, p, c, w, h);
            for (0..i) |j| v -= l[i][j] * u[j];
            u[i] = v / l[i][i];
            dz += u[i] * b[i];
            remaining -= u[i] * u[i];
        }
        out[at] = @floatCast(std.math.clamp(prior[at] + dz, 0, 1));
        if (variance) |map| map[at] = @floatCast(@max(0, remaining / diagonal));
    }
}

const Region = struct {
    sum: f64 = 0,
    n: usize = 0,
    shift: f64 = 0,
    penalty: f64 = 1,
    support: f64 = 0,
    err: f32 = 0,
    fn mean(r: Region) f64 {
        return r.sum / @as(f64, @floatFromInt(r.n));
    }
};
fn order(a: Allocator, w: usize, c: Constraints, out: []f32, d: Diagnostics, report: *Report) !void {
    const ids = c.ownership orelse return error.MissingOwnership;
    const count: usize = std.mem.max(u32, ids);
    if (count >= out.len) return error.InvalidOwner;
    const regions = try a.alloc(Region, count + 1);
    defer a.free(regions);
    @memset(regions, .{});
    for (ids, out, 0..) |id, z, i| if (active(c, i)) {
        regions[id].n += 1;
        regions[id].sum += z;
    };
    for (c.anchors) |p| regions[ids[p.y * w + p.x]].penalty += 100 * p.weight;
    for (c.occlusions) |o| {
        if (o.nearer > count or o.farther > count or o.nearer == o.farther or regions[o.nearer].n == 0 or regions[o.farther].n == 0) return error.InvalidOwner;
        if (!unit(o.gap) or !(o.weight > 0 and o.weight <= 1000)) return error.InvalidParameter;
        regions[o.nearer].support += o.weight;
        regions[o.farther].support += o.weight;
    }
    // Dual coordinate ascent for soft squared hinge constraints.
    const dual = try a.alloc(f64, c.occlusions.len);
    defer a.free(dual);
    @memset(dual, 0);
    for (0..48) |_| {
        var change: f64 = 0;
        for (c.occlusions, dual) |o, *lambda| {
            const near = &regions[o.nearer];
            const far = &regions[o.farther];
            const violation = near.mean() + near.shift + o.gap - far.mean() - far.shift;
            const slack = 0.01 / @as(f64, o.weight);
            const delta = @max(-lambda.*, (violation - slack * lambda.*) / (1 / near.penalty + 1 / far.penalty + slack));
            near.shift -= delta / near.penalty;
            far.shift += delta / far.penalty;
            lambda.* += delta;
            change = @max(change, @abs(delta));
        }
        if (change < 1e-7) break;
    }
    for (regions) |*r| r.sum = 0;
    for (ids, out, 0..) |id, *z, i| if (active(c, i)) {
        const r = &regions[id];
        z.* = @floatCast(std.math.clamp(z.* + r.shift, 0, 1));
        r.sum += z.*;
    };
    for (c.occlusions) |o| {
        const near = &regions[o.nearer];
        const far = &regions[o.farther];
        const err: f32 = @floatCast(@max(0, near.mean() + o.gap - far.mean()));
        near.err = @max(near.err, err);
        far.err = @max(far.err, err);
        report.max_gap_error = @max(report.max_gap_error, err);
    }
    for (ids, 0..) |id, i| if (active(c, i)) {
        const r = regions[id];
        if (d.residual) |map| map[i] = r.err;
        if (d.ordering) |map| map[i] = @floatCast(r.support / (1 + r.support) / (1 + 10 * r.err));
    };
}

pub fn solve(a: Allocator, w: usize, h: usize, prior: []const f32, c: Constraints, out: []f32, d: Diagnostics) !Report {
    const n = try std.math.mul(usize, w, h);
    if (n == 0 or n >= std.math.maxInt(u32) or prior.len != n or out.len != n) return error.InvalidShape;
    if (c.anchors.len > max_anchors or !(c.radius >= 1 and std.math.isFinite(c.radius))) return error.InvalidParameter;
    const destinations = [_]?[]f32{ out, d.variance, d.residual, d.ordering };
    for (destinations, 0..) |opt, j| if (opt) |dst| {
        if (dst.len != n) return error.InvalidShape;
        for (destinations[0..j]) |prev| if (prev) |src| try disjoint(src, dst);
        inline for (.{ prior, c.anchors, c.occlusions }) |src| try disjoint(src, dst);
        inline for (.{ c.foreground, c.ownership, c.cuts }) |input| if (input) |src| {
            if (src.len != n) return error.InvalidShape;
            try disjoint(src, dst);
        };
    };
    for (prior) |z| if (!unit(z)) return error.InvalidDepth;
    if (c.foreground) |m| for (m) |v| {
        if (!unit(v)) return error.InvalidMask;
    };
    if (c.cuts) |cuts| for (cuts) |v| {
        if (v > 3) return error.InvalidCut;
    };
    for (c.anchors) |p| {
        if (p.x >= w or p.y >= h or !unit(p.depth) or !(p.weight > 0 and p.weight <= 1000) or !active(c, p.y * w + p.x)) return error.InvalidAnchor;
    }
    @memcpy(out, prior);
    if (d.residual) |v| @memset(v, 0);
    if (d.ordering) |v| @memset(v, 0);
    if (d.variance) |v| for (v, 0..) |*s, i| {
        s.* = if (active(c, i)) 1 else 0;
    };
    if (c.anchors.len != 0) {
        const labels = try a.alloc(u32, n);
        defer a.free(labels);
        try components(a, w, c, labels);
        try condition(w, c, labels, prior, out, d.variance);
    }
    var report = Report{};
    if (c.occlusions.len > 0) try order(a, w, c, out, d, &report);
    for (c.anchors) |p| {
        const at = p.y * w + p.x;
        const delta = @abs(out[at] - p.depth);
        report.max_anchor_error = @max(report.max_anchor_error, delta);
        if (d.residual) |v| v[at] = @max(v[at], delta);
    }
    return report;
}

/// Select a click maximizing weighted residual variance. Pass the previous
/// solve's variance and a nonnegative importance map (zero excludes a pixel).
pub fn suggest(variance: []const f32, importance: []const f32) !?usize {
    if (variance.len != importance.len) return error.InvalidShape;
    var best: f32 = 0;
    var at: ?usize = null;
    for (variance, importance, 0..) |v, p, i| {
        if (!unit(v) or !unit(p)) return error.InvalidParameter;
        if (v * p > best) {
            best = v * p;
            at = i;
        }
    }
    return at;
}

test "component cuts, exclusion, and edit variance" {
    const z: [6]f32 = @splat(0.5);
    var out: [6]f32 = undefined;
    var v: [6]f32 = undefined;
    var c = Constraints{ .anchors = &.{.{ .x = 0, .y = 0, .depth = 0.2 }}, .cuts = &.{ 0, 1, 0, 0, 1, 0 } };
    _ = try solve(t.allocator, 3, 2, &z, c, &out, .{ .variance = &v });
    try t.expect(out[4] < 0.21 and out[5] == 0.5 and v[0] < 0.011 and v[2] == 1);
    try t.expectEqual(@as(?usize, 2), try suggest(&v, &z));
    c.cuts = null;
    c.ownership = &.{ 1, 1, 2, 1, 1, 2 };
    c.foreground = &.{ 1, 1, 1, 1, 0, 1 };
    _ = try solve(t.allocator, 3, 2, &z, c, &out, .{ .variance = &v });
    try t.expect(out[1] < 0.21 and out[2] == 0.5 and out[4] == 0.5 and v[4] == 0);
    c.foreground = &.{ 0, 1, 1, 1, 1, 1 };
    try t.expectError(error.InvalidAnchor, solve(t.allocator, 3, 2, &z, c, &out, .{}));
}

test "duplicate clicks and cyclic orders expose unsatisfied evidence" {
    const z: [2]f32 = @splat(0.5);
    var out: [2]f32 = undefined;
    var residual: [2]f32 = undefined;
    const c = Constraints{ .ownership = &.{ 0, 1 }, .occlusions = &.{.{ .nearer = 0, .farther = 1, .gap = 0.2 }} };
    const ok = try solve(t.allocator, 2, 1, &z, c, &out, .{});
    try t.expect(ok.max_gap_error < 0.002 and out[0] < out[1]);
    var conflict = c;
    conflict.occlusions = &.{ c.occlusions[0], .{ .nearer = 1, .farther = 0, .gap = 0.2 } };
    conflict.anchors = &.{ .{ .x = 0, .y = 0, .depth = 0.1 }, .{ .x = 0, .y = 0, .depth = 0.9 } };
    const bad = try solve(t.allocator, 2, 1, &z, conflict, &out, .{ .residual = &residual });
    try t.expect(bad.max_gap_error >= 0.199 and residual[0] >= 0.399);
    try t.expectError(error.OverlappingBuffers, solve(t.allocator, 2, 1, &z, c, &out, .{ .variance = &out }));
    _ = try solve(t.allocator, 2, 1, &z, .{}, &out, .{});
    try t.expectEqualSlices(f32, &z, &out);
}

test "affine edits preserve interior second differences without clipping" {
    const prior = [_]f32{ 0.3, 0.4, 0.55, 0.4, 0.3 };
    var out: [5]f32 = undefined;
    var v: [5]f32 = undefined;
    _ = try solve(t.allocator, 5, 1, &prior, .{ .model = .affine, .radius = 2, .anchors = &.{
        .{ .x = 0, .y = 0, .depth = 0.2 }, .{ .x = 4, .y = 0, .depth = 0.5 },
    } }, &out, .{ .variance = &v });
    try t.expect(out[0] < 0.21 and out[4] > 0.49);
    for (1..4) |i| try t.expectApproxEqAbs(prior[i - 1] + prior[i + 1] - 2 * prior[i], out[i - 1] + out[i + 1] - 2 * out[i], 1e-6);
    try t.expect(v[0] < 0.01 and v[4] < 0.01);
}
