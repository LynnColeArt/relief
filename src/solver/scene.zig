//! Region segmentation and ordinal depth from contour junctions.
const std = @import("std");
const disjoint = @import("../plane.zig").disjoint;
const RGB = [3]f32;
const Allocator = std.mem.Allocator;

pub const Options = struct {
    /// Graph merge scale in 8-bit perceptual color units.
    scale: f32 = 400,
    /// Zero selects an area proportional to the image size.
    min_area: u32 = 0,
    /// Lower regions are usually closer in upright ground-supported scenes.
    vertical: f32 = 0.65,
};
pub const Report = struct { regions: usize, junctions: usize, conflicts: usize };

const Component = struct {
    parent: u32,
    size: u32 = 1,
    internal: f32 = 0,

    fn root(c: []Component, i: u32) u32 {
        var p = i;
        while (p != c[p].parent) {
            c[p].parent = c[c[p].parent].parent;
            p = c[p].parent;
        }
        return p;
    }

    fn limit(self: Component, scale: f32) f32 {
        return self.internal + scale / float(self.size);
    }
};
fn float(x: anytype) f32 {
    return @floatFromInt(x);
}

const Edge = struct { a: u32, b: u32, next: u32 };
const end = std.math.maxInt(u32);

pub fn segment(alloc: Allocator, w: usize, rgb: []const RGB, opt: Options, labels: []u32) !usize {
    if (w < 2 or rgb.len < 4 or rgb.len % w != 0 or rgb.len / w < 2 or rgb.len > end / 2 or labels.len != rgb.len) return error.InvalidShape;
    if (!(opt.scale > 0 and std.math.isFinite(opt.scale))) return error.InvalidParameter;
    try disjoint(rgb, labels);
    const n = rgb.len;
    const c = try alloc.alloc(Component, n);
    defer alloc.free(c);
    const colors = try alloc.alloc(RGB, n);
    defer alloc.free(colors);
    for (rgb, colors, 0..) |p, *dst, i| {
        c[i] = .{ .parent = @intCast(i) };
        for (p, dst) |v, *d| {
            if (!(v >= 0 and v <= 1)) return error.InvalidColor;
            d.* = @sqrt(v) * 255;
        }
    }
    // Bucket sorting keeps both passes linear in the number of grid edges.
    const edges = try alloc.alloc(Edge, 2 * n - w - n / w);
    defer alloc.free(edges);
    var heads: [256]u32 = @splat(end);
    var count: u32 = 0;
    for (colors, 0..) |p, i| {
        for ([_]usize{ 1, w }) |step| {
            if (i < step or (step == 1 and i % w == 0)) continue;
            var sum: f32 = 0;
            for (p, colors[i - step]) |a, b| sum += (a - b) * (a - b);
            const k: usize = @intFromFloat(@round(@sqrt(sum / 3)));
            edges[count] = .{ .a = @intCast(i - step), .b = @intCast(i), .next = heads[k] };
            heads[k] = count;
            count += 1;
        }
    }
    const minimum = if (opt.min_area != 0) opt.min_area else @max(4, n / 1500);
    for ([_]bool{ false, true }) |cleanup| {
        for (heads, 0..) |head, k| {
            var e = head;
            while (e != end) : (e = edges[e].next) {
                var a = Component.root(c, edges[e].a);
                var b = Component.root(c, edges[e].b);
                if (a == b) continue;
                if (c[a].size < c[b].size) std.mem.swap(u32, &a, &b);
                if (cleanup) {
                    if (c[b].size >= minimum) continue;
                } else if (float(k) > @min(c[a].limit(opt.scale), c[b].limit(opt.scale))) continue;
                c[b].parent = a;
                c[a].size += c[b].size;
                c[a].internal = float(k);
            }
        }
    }
    var regions: u32 = 0;
    for (c, 0..) |item, i| if (item.parent == i) {
        labels[i] = regions;
        regions += 1;
    };
    for (labels, 0..) |*label, i| label.* = labels[Component.root(c, @intCast(i))];
    return regions;
}

const Junction = struct { front: u32, left: u32, right: u32 };

// Trace a square around a grid vertex. Exactly three contiguous arcs must
// meet, with one spanning a half turn and two shorter arcs on its far side.
fn trace(labels: []const u32, w: usize, x: usize, y: usize, r: usize) ?Junction {
    var ids: [3]u32 = undefined;
    var lengths: [3]usize = @splat(0);
    var runs: usize = 0;
    var previous = labels[(y - r + 1) * w + x - r];
    for (0..4) |side| {
        for (0..2 * r - 1) |i| {
            const index = switch (side) {
                0 => (y - r) * w + x - r + i,
                1 => (y - r + i) * w + x + r - 1,
                2 => (y + r - 1) * w + x + r - 1 - i,
                else => (y + r - 1 - i) * w + x - r,
            };
            const value = labels[index];
            if (value != previous) {
                if (runs == 3) return null;
                ids[runs] = value;
                runs += 1;
                previous = value;
            }
            if (runs != 0) lengths[runs - 1] += 1;
        }
    }
    if (runs != 3) return null;
    lengths[2] = 8 * r - 4 - lengths[0] - lengths[1];
    for (lengths, 0..) |len, i| {
        if (len < 4 * r - 3 or len > 4 * r - 1) continue;
        const a = (i + 1) % 3;
        const b = (i + 2) % 3;
        if (@min(lengths[a], lengths[b]) < r) continue;
        return .{ .front = ids[i], .left = ids[a], .right = ids[b] };
    }
    return null;
}

const Region = struct {
    rows: f64 = 0,
    area: usize = 0,
    base: f32 = 0,
    value: f32 = 0,
    sum: f32 = 0,
    degree: usize = 0,
};

/// Linear RGB and three disjoint row-major planes. Distance and the
/// prior-only comparison use 0 near, 1 far. IDs are dense from zero.
pub fn solve(alloc: Allocator, w: usize, h: usize, rgb: []const RGB, opt: Options, labels: []u32, distance: []f32, prior: []f32) !Report {
    const n = try std.math.mul(usize, w, h);
    if (w < 2 or h < 2 or n > end / 2 or rgb.len != n or labels.len != n or distance.len != n or prior.len != n) return error.InvalidShape;
    if (!(opt.scale > 0 and std.math.isFinite(opt.scale) and opt.vertical >= 0 and opt.vertical <= 1)) return error.InvalidParameter;
    try disjoint(rgb, labels);
    for ([_][]f32{ distance, prior }) |p| {
        try disjoint(rgb, p);
        try disjoint(labels, p);
    }
    try disjoint(distance, prior);
    const count = try segment(alloc, w, rgb, opt, labels);
    return order(alloc, w, h, labels, count, opt.vertical, distance, prior);
}

/// Order supplied surfaces with the same junction votes as solve. IDs must
/// cover [0, count). Disconnected pixels with one ID share a single depth.
pub fn order(alloc: Allocator, w: usize, h: usize, labels: []const u32, count: usize, vertical: f32, distance: []f32, prior: []f32) !Report {
    const n = try std.math.mul(usize, w, h);
    if (w < 2 or h < 2 or n > end / 2 or labels.len != n or distance.len != n or prior.len != n) return error.InvalidShape;
    if (count == 0 or count > n or !(vertical >= 0 and vertical <= 1)) return error.InvalidParameter;
    try disjoint(labels, distance);
    try disjoint(labels, prior);
    try disjoint(distance, prior);
    const regions = try alloc.alloc(Region, count);
    defer alloc.free(regions);
    @memset(regions, .{});
    for (labels, 0..) |id, i| {
        if (id >= count) return error.InvalidLabel;
        regions[id].area += 1;
        regions[id].rows += @floatFromInt(i / w);
    }
    for (regions) |*reg| {
        if (reg.area == 0) return error.InvalidLabel;
        const mean: f32 = @floatCast(reg.rows / @as(f64, @floatFromInt(reg.area)));
        reg.base = 0.5 + vertical * (mean / float(h - 1) - 0.5);
        reg.value = reg.base;
    }
    var graph: std.ArrayList(Junction) = .empty;
    defer graph.deinit(alloc);
    const r = @max(3, @min(w, h) / 100);
    var y = r * 2;
    while (y + 2 * r <= h) : (y += 1) {
        var x = r * 2;
        while (x + 2 * r <= w) : (x += 1) {
            const i = y * w + x;
            const a = labels[i - w - 1];
            const b = labels[i - w];
            const c = labels[i - 1];
            const d = labels[i];
            if (@as(u8, @intFromBool(a != b)) + @as(u8, @intFromBool(a != c)) + @as(u8, @intFromBool(b != d)) + @as(u8, @intFromBool(c != d)) != 3) continue;
            const j = trace(labels, w, x, y, r) orelse continue;
            const outer = trace(labels, w, x, y, 2 * r) orelse continue;
            if (!std.meta.eql(j, outer)) continue;
            try graph.append(alloc, j);
            regions[j.front].degree += 2;
            regions[j.left].degree += 1;
            regions[j.right].degree += 1;
        }
    }
    // Damped Jacobi on a screened graph Laplacian. Normalize the anchor
    // by degree so repeated junctions cannot overwhelm a region.
    var conflicts: usize = 0;
    if (graph.items.len > 0) {
        for (0..24) |_| {
            for (regions) |*reg| reg.sum = 0;
            for (graph.items) |j| {
                for ([_]u32{ j.left, j.right }) |back| {
                    regions[j.front].sum += regions[back].value + 0.16;
                    regions[back].sum += regions[j.front].value - 0.16;
                }
            }
            for (regions) |*reg| {
                if (reg.degree == 0) continue;
                const anchor = 0.5 * float(reg.degree);
                const target = (reg.sum + anchor * reg.base) / (float(reg.degree) + anchor);
                reg.value = std.math.clamp((reg.value + target) * 0.5, 0, 1);
            }
        }
        for (graph.items) |j| {
            if (regions[j.front].value <= @max(regions[j.left].value, regions[j.right].value)) conflicts += 1;
        }
    }
    for (labels, distance, prior) |id, *z, *p| {
        z.* = 1 - regions[id].value;
        p.* = 1 - regions[id].base;
    }
    return .{ .regions = count, .junctions = graph.items.len, .conflicts = conflicts };
}

test "T ownership survives rotation and an opposing vertical prior" {
    const t = std.testing;
    const w = 48;
    var pixels: [w * w]RGB = undefined;
    var ids: [w * w]u32 = undefined;
    var z: [w * w]f32 = undefined;
    var prior: [w * w]f32 = undefined;
    for (0..4) |turn| {
        for (&pixels, 0..) |*p, i| {
            const a = if (turn % 2 == 0) i / w else i % w;
            const b = if (turn % 2 == 0) i % w else i / w;
            const front = if (turn < 2) a < w / 2 else a >= w / 2;
            p.* = @splat(if (front) @as(f32, 0.5) else if (b < w / 2) @as(f32, 0) else @as(f32, 1));
        }
        const report = try solve(t.allocator, w, w, &pixels, .{}, &ids, &z, &prior);
        try t.expectEqual(3, report.regions);
        try t.expectEqual(1, report.junctions);
        try t.expectEqual(0, report.conflicts);
        for (pixels, z) |p, d| if (p[0] != 0.5) {
            try t.expect(d > z[if (turn < 2) 0 else w * w - 1] + 0.02);
        };
    }
}

test "X junction and uniform surface supply no ordering" {
    const t = std.testing;
    const w = 32;
    var pixels: [w * w]RGB = undefined;
    var ids: [w * w]u32 = undefined;
    var z: [w * w]f32 = undefined;
    var prior: [w * w]f32 = undefined;
    for (&pixels, 0..) |*p, i| p.* = @splat(float(i % w / (w / 2) + 2 * (i / (w * w / 2))) / 3);
    const report = try solve(t.allocator, w, w, &pixels, .{ .vertical = 0 }, &ids, &z, &prior);
    try t.expectEqual(4, report.regions);
    try t.expectEqual(0, report.junctions);
    for (z) |d| try t.expectEqual(0.5, d);
    @memset(&pixels, @splat(0.3));
    const flat = try solve(t.allocator, w, w, &pixels, .{}, &ids, &z, &prior);
    try t.expectEqual(1, flat.regions);
    for (z) |d| try t.expectEqual(0.5, d);
    try t.expectError(error.OverlappingBuffers, solve(t.allocator, w, w, &pixels, .{}, &ids, &z, &z));
    pixels[0][0] = std.math.nan(f32);
    try t.expectError(error.InvalidColor, solve(t.allocator, w, w, &pixels, .{}, &ids, &z, &prior));
}

test "supplied owners replay automatic ordering and reject missing or invalid IDs" {
    const t = std.testing;
    var rgb: [1024]RGB = undefined;
    for (&rgb, 0..) |*pixel, i| pixel.* = @splat(if (i < 512) @as(f32, 0.5) else if (i % 32 < 16) @as(f32, 0) else @as(f32, 1));
    var ids: [1024]u32 = undefined;
    var z: [1024]f32 = undefined;
    var prior: [1024]f32 = undefined;
    const report = try solve(t.allocator, 32, 32, &rgb, .{}, &ids, &z, &prior);
    const expected = z;
    const base = prior;
    try t.expectEqual(report, try order(t.allocator, 32, 32, &ids, report.regions, 0.65, &z, &prior));
    try t.expectEqualSlices(f32, &expected, &z);
    try t.expectEqualSlices(f32, &base, &prior);
    try t.expectError(error.InvalidLabel, order(t.allocator, 32, 32, &ids, 4, 0, &z, &prior));
    ids[0] = 3;
    try t.expectError(error.InvalidLabel, order(t.allocator, 32, 32, &ids, 3, 0, &z, &prior));
}
