//! Competing depth primitives and one anchored ownership feedback step.
const std = @import("std");
const ownership = @import("ownership.zig");
const graph = @import("correspondence.zig");
const RGB = [3]f32;
const Allocator = std.mem.Allocator;
const none = std.math.maxInt(u32);
pub const Mode = enum(u8) { linked, gate, primitive, repeat, joint };
pub const Kind = enum { plane, fold_x, fold_y, cylinder_x, cylinder_y, cap, radial, bilateral, quadratic };
const families = std.meta.tags(Kind);
pub const Report = struct {
    cut: ownership.Report,
    links: graph.Report = .{},
    counts: [families.len]usize = @splat(0),
};
const Vec = [6]f64;
const Point = struct { x: f64, y: f64 };
fn real(i: anytype) f64 {
    return @floatFromInt(i);
}

fn basis(k: Kind, p: Point) Vec {
    const x = p.x;
    const y = p.y;
    const xx = x * x;
    const yy = y * y;
    const r = xx + yy;
    const z: Vec = .{ 1, x, y, 0, 0, 0 };
    return switch (k) {
        .plane => z,
        .fold_x => .{ 1, x, y, @abs(x), 0, 0 },
        .fold_y => .{ 1, x, y, @abs(y), 0, 0 },
        .cylinder_x => .{ 1, x, y, @sqrt(@max(0, 1 - xx)), 0, 0 },
        .cylinder_y => .{ 1, x, y, @sqrt(@max(0, 1 - yy)), 0, 0 },
        .cap => .{ 1, x, y, @sqrt(@max(0, 1 - r)), 0, 0 },
        .radial => .{ 1, x, y, r, r * r, 0 },
        .bilateral => .{ 1, y, xx, yy, xx * y, 0 },
        .quadratic => .{ 1, x, y, xx, x * y, yy },
    };
}
fn rank(k: Kind) usize {
    return switch (k) {
        .plane => 3,
        .radial, .bilateral => 5,
        .quadratic => 6,
        else => 4,
    };
}
fn dot(a: Vec, b: Vec) f64 {
    var s: f64 = 0;
    for (a, b) |x, y| s += x * y;
    return s;
}

const Moments = struct {
    gram: [6]Vec = @splat(@splat(0)),
    rhs: Vec = @splat(0),
    fn add(self: *Moments, v: Vec, z: f64, n: usize) void {
        for (0..n) |i| {
            for (0..i + 1) |j| self.gram[i][j] += v[i] * v[j];
            self.rhs[i] += v[i] * z;
        }
    }
    fn fit(self: Moments, n: usize) Vec {
        var a = self.gram;
        var b = self.rhs;
        for (0..n) |i| {
            a[i][i] += 1e-6;
            for (0..i + 1) |j| {
                for (0..j) |k| a[i][j] -= a[i][k] * a[j][k];
                a[i][j] = if (i == j) @sqrt(a[i][j]) else a[i][j] / a[j][j];
            }
            for (0..i) |j| b[i] -= a[i][j] * b[j];
            b[i] /= a[i][i];
        }
        var i = n;
        while (i > 0) {
            i -= 1;
            for (i + 1..n) |j| b[i] -= a[j][i] * b[j];
            b[i] /= a[i][i];
        }
        return b;
    }
};
const Model = struct {
    lo: [2]usize = .{ none, none },
    hi: [2]usize = .{ 0, 0 },
    first: u32 = none,
    size: usize = 0,
    kind: Kind = .plane,
    params: Vec = @splat(0),
    trusted: bool = false,
    fn point(m: *const Model, w: usize, i: usize) Point {
        return .{ .x = (2 * real(i % w) - real(m.lo[0] + m.hi[0])) / real(m.hi[0] - m.lo[0] + 1), .y = (2 * real(i / w) - real(m.lo[1] + m.hi[1])) / real(m.hi[1] - m.lo[1] + 1) };
    }
    fn predict(m: *const Model, w: usize, i: usize) f64 {
        return dot(m.params, basis(m.kind, m.point(w, i)));
    }
    fn estimate(m: *Model, w: usize, next: []const u32, depth: []const f32) void {
        if (m.size < 64 or m.hi[0] - m.lo[0] < 5 or m.hi[1] - m.lo[1] < 5) return;
        var train: [families.len]Moments = @splat(.{});
        var valid: [512]u32 = undefined;
        var nt: usize = 0;
        var nv: usize = 0;
        var i = m.first;
        // Fixed spatial holdout. Bound work per owner with a deterministic
        // hash subsample rather than a stride that can alias scan lines.
        while (i != none) : (i = next[i]) {
            if ((i *% 2654435761) % m.size >= 1536) continue;
            if (((i % w) / 4 + (i / w) / 4) % 4 == 0) {
                if (nv < valid.len) {
                    valid[nv] = i;
                    nv += 1;
                }
                continue;
            }
            nt += 1;
            const p = m.point(w, i);
            for (families, 0..) |k, j| train[j].add(basis(k, p), depth[i], rank(k));
        }
        if (nt < 32 or nv < 12) return;
        var best = std.math.inf(f64);
        for (families, 0..) |k, j| {
            const b = train[j].fit(rank(k));
            var loss: f64 = 0;
            for (valid[0..nv]) |idx| {
                const e = dot(b, basis(k, m.point(w, idx))) - depth[idx];
                loss += e * e;
            }
            const score = loss + 0.0001 * real(rank(k));
            if (score < best) {
                best = score;
                m.params = b;
                m.kind = k;
                m.trusted = loss / real(nv) < 0.03 * 0.03;
            }
        }
    }
};

const Gate = struct {
    models: []const Model,
    w: usize,
    ids: []const u32,
    depth: []const f32,
    pub fn accept(g: Gate, i: usize, j: usize) bool {
        const a = &g.models[g.ids[i]];
        const b = &g.models[g.ids[j]];
        return a.trusted and b.trusted and @abs(a.predict(g.w, j) - g.depth[j]) < 0.03 and @abs(b.predict(g.w, i) - g.depth[i]) < 0.03;
    }
};

fn project(alloc: Allocator, w: usize, h: usize, rgb: []const RGB, depth: []const f32, ids: []const u32, fit: []const f32, mode: Mode, out: []f32, cut: ownership.Report) !Report {
    var result = Report{ .cut = cut };
    if (mode == .linked or mode == .repeat) {
        result.links = try graph.solve(w, h, rgb, depth, ids, fit, .linked, out);
        return result;
    }
    const models = try alloc.alloc(Model, cut.owners);
    defer alloc.free(models);
    @memset(models, .{});
    const next = try alloc.alloc(u32, ids.len);
    defer alloc.free(next);
    for (ids, 0..) |id, i| {
        const m = &models[id];
        next[i] = m.first;
        m.first = @intCast(i);
        m.size += 1;
        for ([_]usize{ i % w, i / w }, 0..) |x, j| {
            m.lo[j] = @min(m.lo[j], x);
            m.hi[j] = @max(m.hi[j], x);
        }
    }
    for (models) |*m| {
        m.estimate(w, next, depth);
        if (m.trusted) result.counts[@intFromEnum(m.kind)] += 1;
    }
    result.links = try graph.filtered(w, h, rgb, depth, ids, fit, .linked, out, Gate{ .models = models, .w = w, .ids = ids, .depth = depth });
    if (mode != .gate) for (out, ids, 0..) |*z, id, i| {
        const m = &models[id];
        if (!m.trusted) continue;
        const pred = m.predict(w, i);
        if (@abs(pred - depth[i]) < 0.06) z.* = @floatCast(std.math.clamp(0.75 * @as(f64, z.*) + 0.25 * pred, 0, 1));
    };
    return result;
}

/// Repeat is the feedback control. Joint uses the same update with structural
/// screening and regularization. The initial prior anchors both projections.
pub fn solve(alloc: Allocator, w: usize, h: usize, rgb: []const RGB, depth: []const f32, opt: ownership.Options, mode: Mode, ids: []u32, kinds: []u8, fit: []f32) !Report {
    var cut = try ownership.solve(alloc, w, h, rgb, depth, opt, ids, kinds, fit);
    const tmp = try alloc.alloc(f32, depth.len);
    defer alloc.free(tmp);
    var result = try project(alloc, w, h, rgb, depth, ids, fit, mode, tmp, cut);
    if (mode == .joint or mode == .repeat) {
        for (tmp, depth) |*z, d| z.* = 0.75 * d + 0.25 * z.*;
        cut = try ownership.solve(alloc, w, h, rgb, tmp, opt, ids, kinds, fit);
        result = try project(alloc, w, h, rgb, depth, ids, fit, mode, tmp, cut);
    }
    @memcpy(fit, tmp);
    return result;
}

test "held-out blocks select distinct analytic profiles" {
    const w = 40;
    var next: [w * w]u32 = undefined;
    var depth: [w * w]f32 = undefined;
    for (families) |kind| {
        var m = Model{ .lo = .{ 0, 0 }, .hi = .{ w - 1, w - 1 }, .first = 0, .size = w * w };
        for (&next, &depth, 0..) |*link, *z, i| {
            link.* = if (i + 1 == depth.len) none else @intCast(i + 1);
            z.* = @floatCast(dot(.{ 0.4, 0.03, 0.05, 0.14, -0.05, 0.04 }, basis(kind, m.point(w, i))));
        }
        m.estimate(w, &next, &depth);
        try std.testing.expect(m.trusted);
        try std.testing.expectEqual(kind, m.kind);
    }
}

test "a cross-gap prediction must agree in both directions" {
    var models: [2]Model = @splat(.{ .lo = .{ 0, 0 }, .hi = .{ 1, 1 }, .trusted = true, .params = .{ 0.4, 0, 0, 0, 0, 0 } });
    const gate = Gate{ .models = &models, .w = 2, .ids = &.{ 0, 1 }, .depth = &.{ 0.4, 0.4 } };
    try std.testing.expect(gate.accept(0, 1));
    models[1].params[0] = 0.48;
    try std.testing.expect(!gate.accept(0, 1));
    try std.testing.expect(!gate.accept(1, 0));
    models[1].params[0] = 0.4;
    models[0].trusted = false;
    try std.testing.expect(!gate.accept(0, 1));
}

test "feedback keeps a uniform prior and releases all scratch storage" {
    const n = 32 * 32;
    const rgb: [n]RGB = @splat(@splat(0.2));
    const prior: [n]f32 = @splat(0.4);
    var ids: [n]u32 = undefined;
    var kinds: [n]u8 = undefined;
    var fit: [n]f32 = undefined;
    for (std.meta.tags(Mode)) |mode| {
        const r = try solve(std.testing.allocator, 32, 32, &rgb, &prior, .{}, mode, &ids, &kinds, &fit);
        try std.testing.expectEqual(1, r.cut.owners);
        try std.testing.expectEqual(0, r.links.links);
        for (fit) |z| try std.testing.expectApproxEqAbs(@as(f32, 0.4), z, 1e-5);
    }
}

test "interrupted planes pass reciprocal prediction but a similar offset plane fails" {
    const w = 64;
    const n = w * w;
    const rgb: [n]RGB = @splat(@splat(0.4));
    var ids: [n]u32 = undefined;
    var depth: [n]f32 = undefined;
    var out: [n]f32 = undefined;
    for ([_]f32{ 0, 0.05 }) |offset| {
        for (&ids, &depth, 0..) |*id, *z, i| {
            const x = i % w;
            id.* = if (x < 29) 0 else if (x >= 35) 2 else 1;
            z.* = if (id.* == 1) 0.1 else 0.5 + if (id.* == 2) offset else @as(f32, 0);
        }
        const cut = ownership.Report{ .leaves = 3, .owners = 3 };
        const raw = try project(std.testing.allocator, w, w, &rgb, &depth, &ids, &depth, .linked, &out, cut);
        const gated = try project(std.testing.allocator, w, w, &rgb, &depth, &ids, &depth, .gate, &out, cut);
        try std.testing.expect(raw.links.links > 0);
        try std.testing.expectEqual(if (offset == 0) raw.links.links else 0, gated.links.links);
    }
}
