//! Compact rows over a dense logical raster. No allocated sparse matrix.
const std = @import("std");
const plane = @import("../plane.zig");
const topology = @import("domain.zig");
const Camera = @import("camera.zig").Camera;
const Domain = topology.Domain;
const Axis = topology.Axis;

pub const Kind = enum { D, G, K };
pub const Term = enum { x, y, xx, yy, xy };

pub const Row = struct {
    site: usize,
    term: Term,
    indices: [4]usize,
    scale: f64,

    pub fn len(r: Row) usize {
        return switch (r.term) {
            .x, .y => 2,
            .xx, .yy => 3,
            .xy => 4,
        };
    }

    pub fn value(r: Row, z: []const f64) f64 {
        const a, const b, const c, const d = r.indices;
        const first = z[b] - z[a];
        return r.scale * switch (r.term) {
            .x, .y => first,
            .xx, .yy => (z[c] - z[b]) - first,
            .xy => (z[d] - z[c]) - first,
        };
    }

    pub fn scatter(r: Row, v: f64, z: []f64) void {
        const a, const b, const c, const d = r.indices;
        const s = r.scale * v;
        switch (r.term) {
            .x, .y => {
                z[a] -= s;
                z[b] += s;
            },
            .xx, .yy => {
                z[a] += s;
                z[b] -= 2 * s;
                z[c] += s;
            },
            .xy => {
                z[a] += s;
                z[b] -= s;
                z[c] -= s;
                z[d] += s;
            },
        }
    }
};

/// Borrowed topology and calibration must remain unchanged between calls.
pub const Operator = struct {
    domain: Domain,
    kind: Kind,
    columns: usize,
    rows: usize,
    factors: [3]f64,

    pub fn init(kind: Kind, camera: Camera, domain: Domain) !Operator {
        try camera.validate();
        const columns = try domain.validate();
        const x = 1 / camera.pitch_x;
        const y = 1 / camera.pitch_y;
        const factors: [3]f64 = if (kind == .K) .{ x * x, y * y, std.math.sqrt2 * x * y } else .{ x, y, 1 };
        for (factors) |s| if (!(s > 0 and std.math.isFinite(s))) return error.InvalidPitch;
        const max_rows: usize = if (kind == .K) 3 else 2;
        _ = try std.math.mul(usize, columns, max_rows);
        var op = Operator{ .domain = domain, .kind = kind, .columns = columns, .rows = 0, .factors = factors };
        var it = op.iterator();
        while (it.next() != null) op.rows += 1;
        return op;
    }

    pub fn iterator(self: Operator) Iterator {
        return .{ .op = self };
    }

    fn stencil(self: Operator, i: usize, slot: usize) ?Row {
        const dom = self.domain;
        const scale = self.factors[slot];
        if (slot == 2) {
            const right = dom.next(i, .x) orelse return null;
            const down = dom.next(i, .y) orelse return null;
            const corner = dom.next(right, .y) orelse return null;
            _ = dom.next(down, .x) orelse return null;
            return .{ .site = i, .term = .xy, .indices = .{ i, right, down, corner }, .scale = scale };
        }
        const axis: Axis = if (slot == 0) .x else .y;
        const edge = if (self.kind == .D) dom.difference(i, axis) orelse return null else [2]usize{ i, dom.next(i, axis) orelse return null };
        if (self.kind == .K) {
            const last = dom.next(edge[1], axis) orelse return null;
            return .{ .site = i, .term = if (slot == 0) .xx else .yy, .indices = .{ i, edge[1], last, 0 }, .scale = scale };
        }
        return .{ .site = i, .term = if (slot == 0) .x else .y, .indices = .{ edge[0], edge[1], 0, 0 }, .scale = scale };
    }

    fn check(self: Operator, input: []const f64, output: []f64, transposed: bool) !void {
        if (input.len != (if (transposed) self.rows else self.columns) or output.len != (if (transposed) self.columns else self.rows)) return error.ShapeMismatch;
        try plane.disjoint(input, output);
        try self.domain.checkOutput(output);
    }

    pub fn apply(self: Operator, z: []const f64, out: []f64) !void {
        try self.check(z, out, false);
        var it = self.iterator();
        for (out) |*v| v.* = it.next().?.value(z);
    }

    pub fn transpose(self: Operator, v: []const f64, out: []f64) !void {
        try self.check(v, out, true);
        @memset(out, 0);
        var it = self.iterator();
        for (v) |w| it.next().?.scatter(w, out);
    }
};

pub const Iterator = struct {
    op: Operator,
    site: usize = 0,
    slot: usize = 0,
    pub fn next(self: *Iterator) ?Row {
        while (self.site < self.op.columns) {
            const i = self.site;
            const k = self.slot;
            self.slot += 1;
            if (self.slot == (if (self.op.kind == .K) @as(usize, 3) else 2)) {
                self.slot = 0;
                self.site += 1;
            }
            if (self.op.stencil(i, k)) |r| return r;
        }
        return null;
    }
};
