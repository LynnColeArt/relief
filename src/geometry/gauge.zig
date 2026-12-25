//! Components of the active first-derivative graph. Projection is Euclidean,
//! even if the data objective uses unequal positive precision weights.
const std = @import("std");
const plane = @import("../plane.zig");
const Operator = @import("operators.zig").Operator;

pub const absent = std.math.maxInt(usize);
pub const Component = struct {
    size: usize = 0,
    anchored: bool = false,
    mean: f64 = 0,
    correction: f64 = 0,
};

fn root(parents: []usize, start: usize) usize {
    var i = start;
    while (parents[i] != i) {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    return i;
}

fn checkWeights(weights: ?[]const f64, n: usize, labels: []usize, groups: []Component) !void {
    const w = weights orelse return;
    if (w.len != n) return error.ShapeMismatch;
    try plane.disjoint(w, labels);
    try plane.disjoint(w, groups);
    for (w) |v| if (v < 0 or !std.math.isFinite(v)) return error.InvalidWeight;
}

pub const Gauge = struct {
    labels: []const usize,
    components: []Component,

    /// Supply one label and one potential component per raster site. Zero
    /// row weights disable edges. Anchors use a separate raster of precisions.
    pub fn initInto(op: Operator, weights: ?[]const f64, anchors: ?[]const f64, label_storage: []usize, component_storage: []Component) !Gauge {
        if (op.kind == .K) return error.ExpectedFirstDerivative;
        const n = op.columns;
        if (label_storage.len < n or component_storage.len < n) return error.ShortBuffer;
        const labels = label_storage[0..n];
        const groups = component_storage[0..n];
        try plane.disjoint(labels, groups);
        try op.domain.checkOutput(labels);
        try op.domain.checkOutput(groups);
        try checkWeights(weights, op.rows, labels, groups);
        try checkWeights(anchors, n, labels, groups);
        if (anchors) |w| for (w, 0..) |v, i| if (v > 0 and !op.domain.contains(i)) return error.AnchorOutsideSupport;

        for (labels, 0..) |*id, i| id.* = if (op.domain.contains(i)) i else absent;
        var it = op.iterator();
        for (0..op.rows) |i| {
            const edge = it.next().?;
            if (weights) |w| if (w[i] == 0) continue;
            const a = root(labels, edge.indices[0]);
            const b = root(labels, edge.indices[1]);
            labels[@max(a, b)] = @min(a, b);
        }
        // Finish compression before reusing the parent array for dense IDs.
        for (labels, 0..) |*id, i| if (id.* != absent) {
            id.* = root(labels, i);
        };
        var count: usize = 0;
        for (labels, 0..) |*id, i| {
            if (id.* == absent) continue;
            if (id.* == i) {
                groups[count] = .{};
                id.* = count;
                count += 1;
            } else id.* = labels[id.*];
            groups[id.*].size += 1;
            if (anchors) |w| if (w[i] > 0) {
                groups[id.*].anchored = true;
            };
        }
        return .{ .labels = labels, .components = groups[0..count] };
    }

    /// Remove only the constant modes of unanchored components. Holes
    /// are outside the space and always get zero in the projected vector.
    pub fn project(self: Gauge, v: []f64) !void {
        if (v.len != self.labels.len) return error.ShapeMismatch;
        try plane.disjoint(v, self.labels);
        try plane.disjoint(v, self.components);
        for (self.components) |*c| {
            c.mean = 0;
            c.correction = 0;
        }
        for (self.labels, v) |id, value| {
            if (id == absent) continue;
            if (!std.math.isFinite(value)) return error.NonFinite;
            const c = &self.components[id];
            if (c.anchored) continue;
            // Compensate the mean so offsets do not accumulate with image size.
            const term = value / @as(f64, @floatFromInt(c.size)) - c.correction;
            const sum = c.mean + term;
            c.correction = (sum - c.mean) - term;
            c.mean = sum;
        }
        for (self.labels, v) |id, value| {
            if (id != absent and !std.math.isFinite(value - self.components[id].mean)) return error.Overflow;
        }
        for (self.labels, v) |id, *value| {
            if (id == absent) value.* = 0 else if (!self.components[id].anchored) value.* -= self.components[id].mean;
        }
    }
};
