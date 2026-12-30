//! Connected surface ownership by minimum-cost pruning of a region tree.
const std = @import("std");
pub const photometric = @import("photometric.zig");
const scene = @import("scene.zig");
const disjoint = @import("../plane.zig").disjoint;
const RGB = [3]f32;
const Allocator = std.mem.Allocator;
const Vec = [6]f64;
const none = std.math.maxInt(u32);
pub const Kind = enum(u8) { constant, plane, quadratic };
pub const Report = struct { leaves: usize, owners: usize = 0, models: [3]usize = @splat(0), prior_fallback: bool = false, lighting: enum { off, supplied, inferred, ambiguous, unsupported } = .off, azimuth: f64 = 0 };
pub const TransportStage = enum(u8) { both, construction, pruning, compete };
pub const Options = struct {
    scale: f32 = 400,
    shading: photometric.Options = .{},
    /// Set null for independent depth, or use the vertical strength from scene.solve.
    scene_vertical: ?f64 = 0.65,
    max_kind: Kind = .quadratic,
    /// Depth noise in normalized map units.
    sigma: f64 = 0.10,
    /// Penalize crossing visible edges.
    boundary: f64 = 0.30,
    /// Blend multiscale continuation evidence into edge costs in [0,1].
    transport: f64 = 0,
    /// Compete compares pruning-only with full transport on identical leaves.
    transport_stage: TransportStage = .both,
    /// Alternating boundary sweeps after pruning. Zero preserves the tree cut.
    reassign_passes: u8 = 0,
};

fn f(n: anytype) f64 {
    return @floatFromInt(n);
}
fn basis(i: usize, w: usize, h: usize) Vec {
    const x = 2 * f(i % w) / f(w - 1) - 1;
    const y = 2 * f(i / w) / f(h - 1) - 1;
    return .{ 1, x, y, x * x, x * y, y * y };
}
fn dot(a: Vec, b: Vec) f64 {
    var s: f64 = 0;
    for (a, b) |x, y| s += x * y;
    return s;
}
const model_cost = [_]f64{ 1, 2.2, 4.5 };
const Node = struct {
    gram: [6]Vec = @splat(@splat(0)),
    rhs: Vec = @splat(0),
    zz: f64 = 0,
    color: [3]f64 = @splat(0),
    penalty: f64 = 0,
    cost: f64 = 0,
    params: Vec = @splat(0),
    kind: Kind = .constant,
    parent: u32 = none,
    owner: u32 = none,
    label: u32 = none,
    split: bool = false,

    fn add(self: *Node, v: Vec, z: f64, p: RGB) void {
        for (v, 0..) |a, i| {
            self.rhs[i] += a * z;
            for (0..i + 1) |j| self.gram[i][j] += a * v[j];
        }
        self.zz += z * z;
        for (&self.color, p) |*s, c| s.* += @sqrt(c);
    }
    fn join(a: *const Node, b: *const Node, penalty: f64) Node {
        var n = Node{ .zz = a.zz + b.zz, .penalty = a.penalty + b.penalty + penalty };
        for (0..6) |i| {
            n.rhs[i] = a.rhs[i] + b.rhs[i];
            for (0..i + 1) |j| n.gram[i][j] = a.gram[i][j] + b.gram[i][j];
        }
        for (0..3) |i| n.color[i] = a.color[i] + b.color[i];
        return n;
    }

    // Nested ridge fits share a Cholesky factor. Sum of squared whitened
    // RHS entries gives the reduction in penalized residual at each rank.
    fn choose(self: *Node, weight: f64, split_cost: f64, max_kind: Kind, photo: ?*const photometric.Moments, light: photometric.Light, strength: f64) void {
        var L: [6]Vec = @splat(@splat(0));
        var t: Vec = @splat(0);
        var residual = self.zz;
        self.cost = split_cost;
        self.split = true;
        const rank: usize = switch (max_kind) {
            .constant => 1,
            .plane => 3,
            .quadratic => 6,
        };
        for (0..rank) |i| {
            for (0..i + 1) |j| {
                var v = self.gram[i][j];
                for (0..j) |k| v -= L[i][k] * L[j][k];
                if (i == j) {
                    const ridge = photometric.regularizer[i];
                    L[i][i] = @sqrt(@max(0, v) + ridge);
                } else L[i][j] = v / L[j][j];
            }
            t[i] = self.rhs[i];
            for (0..i) |j| t[i] -= L[i][j] * t[j];
            t[i] /= L[i][i];
            residual -= t[i] * t[i];
            const complexity: f64 = switch (i) {
                0 => model_cost[0],
                2 => model_cost[1],
                5 => model_cost[2],
                else => continue,
            };
            var cost = weight * @max(0, residual) + complexity + self.penalty;
            const joint = i == 5 and photo != null and photo.?.yy > 0;
            if (!joint and cost >= self.cost) continue;
            var params: Vec = @splat(0);
            var j = i + 1;
            while (j > 0) {
                j -= 1;
                var v = t[j];
                for (j + 1..i + 1) |k| v -= L[k][j] * params[k];
                params[j] = v / L[j][j];
            }
            if (joint) {
                const result = photometric.refine(self, photo.?, params, light, strength);
                cost = weight * result.cost + complexity + self.penalty;
                params = result.params;
            }
            if (cost >= self.cost) continue;
            self.cost = cost;
            self.split = false;
            self.params = params;
            self.kind = switch (i) {
                0 => .constant,
                2 => .plane,
                else => .quadratic,
            };
        }
    }
};

// Child indices precede parents, so the same tree can be scored under
// several lighting hypotheses without regenerating the segmentation.
fn score(nodes: []Node, leaves: usize, weight: f64, kind: Kind, photo: []const photometric.Moments, light: photometric.Light, strength: f64) f64 {
    for (nodes) |*node| node.cost = 0;
    for (nodes, 0..) |*node, i| {
        const children = if (i < leaves) std.math.inf(f64) else node.cost;
        node.choose(weight, children, kind, if (photo.len != 0) &photo[i] else null, light, strength);
        if (node.parent != none) nodes[node.parent].cost += node.cost;
    }
    return nodes[nodes.len - 1].cost;
}

const Edge = struct {
    a: u32,
    b: u32,
    count: u32 = 1,
    contrast: f64,
    jump: f64,
    adjustment: f64 = 0,
    score: f64 = 0,
    fn byId(_: void, a: Edge, b: Edge) bool {
        return a.a < b.a or (a.a == b.a and a.b < b.b);
    }
    fn cheaper(_: void, a: Edge, b: Edge) bool {
        return a.score < b.score or (a.score == b.score and byId({}, a, b));
    }
    fn multiplier(e: Edge) f64 {
        return 1 + e.adjustment / f(e.count);
    }
    fn rawScore(e: Edge, nodes: []const Node) f64 {
        const a = &nodes[e.a];
        const b = &nodes[e.b];
        var dc: f64 = 0;
        for (a.color, b.color) |x, y| {
            const d = x / a.gram[0][0] - y / b.gram[0][0];
            dc += d * d;
        }
        const dz = @abs(a.rhs[0] / a.gram[0][0] - b.rhs[0] / b.gram[0][0]);
        return e.contrast / f(e.count) + 0.4 * @sqrt(dc / 3) + 0.25 * dz + e.jump / f(e.count);
    }
    fn pruningScore(e: Edge, nodes: []const Node, stage: TransportStage) f64 {
        return switch (stage) {
            .both => e.score,
            .compete => unreachable,
            .construction => e.rawScore(nodes),
            .pruning => e.score * e.multiplier(),
        };
    }
};

fn coalesce(edges: []Edge, nodes: []const Node, stage: TransportStage) []Edge {
    std.mem.sortUnstable(Edge, edges, {}, Edge.byId);
    var n: usize = 0;
    for (edges) |e| {
        if (e.a == e.b) continue;
        if (n > 0 and edges[n - 1].a == e.a and edges[n - 1].b == e.b) {
            edges[n - 1].contrast += e.contrast;
            edges[n - 1].jump += e.jump;
            edges[n - 1].adjustment += e.adjustment;
            edges[n - 1].count += e.count;
        } else {
            edges[n] = e;
            n += 1;
        }
    }
    for (edges[0..n]) |*e| {
        e.score = e.rawScore(nodes);
        if (stage != .pruning) e.score *= e.multiplier();
    }
    std.mem.sortUnstable(Edge, edges[0..n], {}, Edge.cheaper);
    return edges[0..n];
}

/// Inputs are contiguous linear RGB and normalized distance. Output dense
/// owner IDs, model degree codes and fitted distance in separate planes.
pub fn solve(alloc: Allocator, w: usize, h: usize, rgb: []const RGB, depth: []const f32, opt: Options, ids: []u32, kinds: []u8, fit: []f32) !Report {
    const n = try std.math.mul(usize, w, h);
    if (w < 2 or h < 2 or n > 4096 * 4096 or rgb.len != n or depth.len != n or ids.len != n or kinds.len != n or fit.len != n) return error.InvalidShape;
    if (opt.reassign_passes > 16) return error.InvalidParameter;
    if (!(opt.sigma >= 0.001 and opt.sigma <= 1 and opt.boundary >= 0 and opt.boundary <= 100 and opt.transport >= 0 and opt.transport <= 1)) return error.InvalidParameter;
    if (opt.scene_vertical) |v| if (!(v >= 0 and v <= 1)) return error.InvalidParameter;
    inline for (.{ ids, kinds, fit }) |out| {
        try disjoint(rgb, out);
        try disjoint(depth, out);
    }
    try disjoint(ids, kinds);
    try disjoint(ids, fit);
    try disjoint(kinds, fit);
    for (depth) |z| if (!(z >= 0 and z <= 1)) return error.InvalidDepth;
    const sh = opt.shading;
    if (!(sh.strength >= 0 and sh.strength <= 2 and sh.slant >= 0 and sh.slant <= 2)) return error.InvalidParameter;
    if (sh.azimuth) |angle| if (!std.math.isFinite(angle)) return error.InvalidParameter;
    const leaves = try scene.segment(alloc, w, rgb, .{ .scale = opt.scale }, ids);
    if (opt.transport_stage != .compete) return solveTree(alloc, w, h, rgb, depth, opt, leaves, ids, kinds, fit);
    var candidate = opt;
    candidate.transport_stage = .pruning;
    if (opt.transport == 0 or leaves <= 2) return solveTree(alloc, w, h, rgb, depth, candidate, leaves, ids, kinds, fit);

    // Keep only the alternate output planes alive across solves. Both trees
    // start from the same connected labels, with identical pruning rules.
    const alt_ids = try alloc.dupe(u32, ids);
    defer alloc.free(alt_ids);
    const first = try solveTree(alloc, w, h, rgb, depth, candidate, leaves, ids, kinds, fit);
    candidate.transport_stage = .both;
    const alt_kinds = try alloc.alloc(u8, n);
    defer alloc.free(alt_kinds);
    const alt_fit = try alloc.alloc(f32, n);
    defer alloc.free(alt_fit);
    const second = try solveTree(alloc, w, h, rgb, depth, candidate, leaves, alt_ids, alt_kinds, alt_fit);
    if (selectionCost(first, fit, depth, opt.sigma) <= selectionCost(second, alt_fit, depth, opt.sigma)) return first;
    @memcpy(ids, alt_ids);
    @memcpy(kinds, alt_kinds);
    @memcpy(fit, alt_fit);
    return second;
}

// Tree barriers depend on merge history. Compare the returned fits using
// only the common depth residual and per-model complexity.
fn selectionCost(report: Report, fit: []const f32, depth: []const f32, sigma: f64) f64 {
    var squared: f64 = 0;
    for (fit, depth) |z, target| {
        const d: f64 = z - target;
        squared += d * d;
    }
    const m = report.models;
    return 1000 * squared / (f(depth.len) * sigma * sigma) + model_cost[0] * f(m[0]) + model_cost[1] * f(m[1]) + model_cost[2] * f(m[2]);
}

fn solveTree(alloc: Allocator, w: usize, h: usize, rgb: []const RGB, depth: []const f32, opt: Options, leaves: usize, ids: []u32, kinds: []u8, fit: []f32) !Report {
    const n = depth.len;
    const sh = opt.shading;
    var report = Report{ .leaves = leaves };
    const nodes = try alloc.alloc(Node, 2 * leaves - 1);
    defer alloc.free(nodes);
    @memset(nodes[0..leaves], .{});
    const photo = try alloc.alloc(photometric.Moments, if (sh.strength > 0 and opt.max_kind == .quadratic) nodes.len else 0);
    defer alloc.free(photo);
    if (photo.len != 0) @memset(photo[0..leaves], .{});
    var list: std.ArrayList(Edge) = .empty;
    defer list.deinit(alloc);
    for (ids, 0..) |a, i| {
        const v = basis(i, w, h);
        nodes[a].add(v, depth[i], rgb[i]);
        if (photo.len != 0) photo[a].add(v, rgb[i]);
        for ([_]usize{ 1, w }) |step| {
            if (i < step or (step == 1 and i % w == 0)) continue;
            const b = ids[i - step];
            if (a == b) continue;
            var d: f64 = 0;
            for (rgb[i], rgb[i - step]) |x, y| {
                const delta = @sqrt(x) - @sqrt(y);
                d += delta * delta;
            }
            const adjustment = if (opt.transport == 0) 0 else opt.transport * (@import("transport.zig").factor(w, rgb, depth, i, step) - 1);
            try list.append(alloc, .{ .adjustment = adjustment, .a = @min(a, b), .b = @max(a, b), .contrast = @sqrt(d / 3), .jump = @abs(depth[i] - depth[i - step]) });
        }
    }
    const weight = 1000 / (f(n) * opt.sigma * opt.sigma);
    var axis = photometric.Axis{};
    if (photo.len != 0) for (photo[0..leaves]) |*m| m.center(&axis);
    const light = axis.direction(sh, w, h);
    var used: u32 = @intCast(leaves);
    var edges = list.items;
    while (used < nodes.len) {
        edges = coalesce(edges, nodes, opt.transport_stage);
        std.debug.assert(edges.len != 0);
        // Disjoint adjacent pairs merge in increasing order each round.
        for (edges) |edge| {
            const a = &nodes[edge.a];
            const b = &nodes[edge.b];
            if (a.parent != none or b.parent != none) continue;
            // A paint edge alone is weak evidence for a split. Repeated
            // depth jumps across the actual interface reinforce it.
            const jump = edge.jump / f(edge.count);
            const penalty = edge.pruningScore(nodes, opt.transport_stage);
            const barrier = opt.boundary * penalty * penalty / 0.09 + jump * jump / 0.04;
            nodes[used] = Node.join(a, b, barrier);
            if (photo.len != 0) photo[used] = photometric.Moments.join(&photo[edge.a], &photo[edge.b]);
            a.parent = used;
            b.parent = used;
            used += 1;
        }
        for (edges) |*e| {
            const a = if (nodes[e.a].parent != none) nodes[e.a].parent else e.a;
            const b = if (nodes[e.b].parent != none) nodes[e.b].parent else e.b;
            e.a = @min(a, b);
            e.b = @max(a, b);
        }
    }
    var selected = light;
    if (photo.len == 0 or photo[photo.len - 1].yy == 0) {
        if (photo.len != 0) report.lighting = .unsupported;
        _ = score(nodes, leaves, weight, opt.max_kind, &.{}, light, 0);
    } else if (sh.azimuth != null) {
        report.lighting = .supplied;
        _ = score(nodes, leaves, weight, opt.max_kind, photo, light, sh.strength);
    } else {
        var opposite = light;
        opposite.x = -light.x;
        opposite.y = -light.y;
        const other = score(nodes, leaves, weight, opt.max_kind, photo, opposite, sh.strength);
        const first = score(nodes, leaves, weight, opt.max_kind, photo, light, sh.strength);
        report.lighting = .inferred;
        // No arbitrary curvature sign when the two explanations tie.
        if (@abs(other - first) < 0.5) {
            report.lighting = .ambiguous;
            _ = score(nodes, leaves, weight, opt.max_kind, &.{}, light, 0);
        } else if (other < first) {
            selected = opposite;
            _ = score(nodes, leaves, weight, opt.max_kind, photo, opposite, sh.strength);
        }
    }
    if (report.lighting == .inferred or report.lighting == .supplied) report.azimuth = std.math.atan2(selected.y, selected.x);
    // A single full-frame fit of the input row prior is circular evidence.
    // If the entire fitted plane is within one noise unit of the ramp,
    // re-score the same tree with only independent constant patches.
    const root = &nodes[nodes.len - 1];
    if (opt.scene_vertical) |vertical| {
        const b = root.params;
        const deviation = @abs(b[0] - 0.5) + @abs(b[1]) + @abs(b[2] + vertical / 2);
        if (leaves > 1 and !root.split and root.kind == .plane and deviation <= opt.sigma) {
            report.prior_fallback = true;
            _ = score(nodes, leaves, weight, .constant, &.{}, light, 0);
        }
    }
    // Propagate the chosen cut from ancestors to leaves without recursion.
    var i = nodes.len;
    while (i > 0) {
        i -= 1;
        const node = &nodes[i];
        if (node.parent != none and nodes[node.parent].owner != none) {
            node.owner = nodes[node.parent].owner;
        } else if (!node.split) {
            node.owner = @intCast(i);
            node.label = @intCast(report.owners);
            report.owners += 1;
            report.models[@intFromEnum(node.kind)] += 1;
        }
    }
    const refine = opt.reassign_passes > 0 and report.owners > 1;
    if (refine) {
        for (ids) |*id| id.* = nodes[id.*].owner;
        reassign(nodes, ids, rgb, depth, w, opt);
    }
    for (ids, kinds, fit, 0..) |*id, *kind, *z, j| {
        const node = &nodes[if (refine) id.* else nodes[id.*].owner];
        id.* = node.label;
        kind.* = @intFromEnum(node.kind);
        z.* = @floatCast(prediction(node, basis(j, w, h)));
    }
    return report;
}

// The source must have a cardinal neighbour and a single connected arc
// in the 8-site ring. The arc itself is a four-connected detour around
// the removed pixel. Treat missing sites at image borders as exterior.
fn removable(ids: []const u32, w: usize, i: usize) bool {
    const x = i % w;
    const up = i >= w;
    const down = i + w < ids.len;
    const left = x != 0;
    const right = x + 1 < w;
    const a = ids[i];
    const ring = [_]bool{
        up and ids[i - w] == a,    up and right and ids[i - w + 1] == a,
        right and ids[i + 1] == a, right and down and ids[i + w + 1] == a,
        down and ids[i + w] == a,  down and left and ids[i + w - 1] == a,
        left and ids[i - 1] == a,  left and up and ids[i - w - 1] == a,
    };
    if (!(ring[0] or ring[2] or ring[4] or ring[6])) return false;
    var starts: usize = 0;
    for (ring, 0..) |inside, j| starts += @intFromBool(inside and !ring[(j + 7) % 8]);
    return starts == 1;
}

fn prediction(node: *const Node, v: Vec) f64 {
    return std.math.clamp(dot(node.params, v), 0, 1);
}

// A dominant frame owner is a plausible backdrop. Find a strict majority
// with a cancellation vote, then verify it before freezing its boundary.
fn frameOwner(ids: []const u32, w: usize) u32 {
    var candidate: u32 = none;
    var votes: usize = 0;
    const h = ids.len / w;
    const perimeter = 2 * (w + h - 2);
    for (0..2) |round| {
        votes = 0;
        for (0..perimeter) |j| {
            // Top and bottom rows, then the two ends of each interior row.
            const i = if (j < w)
                j
            else if (j < 2 * w)
                ids.len - 2 * w + j
            else
                (1 + (j - 2 * w) / 2) * w + (j % 2) * (w - 1);
            if (round == 0 and votes == 0) candidate = ids[i];
            if (ids[i] == candidate) votes += 1 else if (round == 0) {
                votes -= 1;
            }
        }
    }
    return if (votes > perimeter / 2) candidate else none;
}

// Coordinate descent on a fixed set of surfaces. Each candidate earns
// the affinity of its incident same-owner edges, counted once per move.
fn reassign(nodes: []const Node, ids: []u32, rgb: []const RGB, depth: []const f32, w: usize, opt: Options) void {
    const n = ids.len;
    const backdrop = frameOwner(ids, w);
    const inv = 1 / (opt.sigma * opt.sigma);
    for (0..opt.reassign_passes) |pass| {
        var changed = false;
        for (0..n) |index| {
            const i = if (pass % 2 == 0) index else n - 1 - index;
            const a = ids[i];
            if (a == backdrop) continue;
            const adjacent = [_]usize{
                if (i >= w) i - w else i,
                if (i + w < n) i + w else i,
                if (i % w > 0) i - 1 else i,
                if (i % w + 1 < w) i + 1 else i,
            };
            if (ids[adjacent[0]] == a and ids[adjacent[1]] == a and ids[adjacent[2]] == a and ids[adjacent[3]] == a) continue;
            if (!removable(ids, w, i)) continue;
            const v = basis(i, w, n / w);
            var labels = [_]u32{ a, none, none, none, none };
            var costs: [5]f64 = @splat(0);
            var count: usize = 1;
            for (adjacent) |j| {
                if (j == i) continue;
                const b = ids[j];
                if (b == backdrop) continue;
                var k: usize = 0;
                while (k < count and labels[k] != b) k += 1;
                if (k == count) {
                    labels[k] = b;
                    count += 1;
                }
                var contrast: f64 = 0;
                for (rgb[i], rgb[j]) |c, d| {
                    const delta = @sqrt(c) - @sqrt(d);
                    contrast += delta * delta;
                }
                const dz = depth[i] - depth[j];
                costs[k] -= opt.boundary / (1 + contrast / 0.03 + dz * dz * inv);
            }
            var best: usize = 0;
            for (labels[0..count], 0..) |label, k| {
                const error_z = prediction(&nodes[label], v) - depth[i];
                costs[k] += error_z * error_z * inv;
                if (costs[k] < costs[best] - 1e-10) best = k;
            }
            if (best != 0) {
                ids[i] = labels[best];
                changed = true;
            }
        }
        if (!changed) break;
    }
}

test "constant, sloped and curved maps select their lowest adequate model" {
    const t = std.testing;
    const w = 48;
    const n = w * w;
    const rgb: [n]RGB = @splat(@splat(0.4));
    var z: [n]f32 = undefined;
    var ids: [n]u32 = undefined;
    var kinds: [n]u8 = undefined;
    var fit: [n]f32 = undefined;
    for (0..3) |model| {
        for (&z, 0..) |*v, i| {
            const b = basis(i, w, w);
            v.* = @floatCast(switch (model) {
                0 => @as(f64, 0.4),
                1 => 0.5 + 0.18 * b[1] - 0.15 * b[2],
                else => 0.7 - 0.2 * b[3] + 0.05 * b[4] - 0.22 * b[5],
            });
        }
        const report = try solve(t.allocator, w, w, &rgb, &z, .{}, &ids, &kinds, &fit);
        try t.expectEqual(1, report.owners);
        try t.expectEqual(1, report.models[model]);
        for (kinds, fit, z) |kind, d, expected| {
            try t.expectEqual(model, kind);
            try t.expectApproxEqAbs(expected, d, 0.001);
        }
    }
    try t.expectError(error.OverlappingBuffers, solve(t.allocator, w, w, &rgb, &z, .{}, &ids, &kinds, &z));
    z[0] = std.math.nan(f32);
    try t.expectError(error.InvalidDepth, solve(t.allocator, w, w, &rgb, &z, .{}, &ids, &kinds, &fit));
}

test "tree joins painted stripes but keeps a depth step" {
    const t = std.testing;
    const w = 60;
    const n = w * w;
    var rgb: [n]RGB = undefined;
    var z: [n]f32 = undefined;
    var ids: [n]u32 = undefined;
    var kinds: [n]u8 = undefined;
    var fit: [n]f32 = undefined;
    for (&rgb, &z, 0..) |*p, *d, i| {
        p.* = @splat(if (i % w / 10 % 2 == 0) @as(f32, 0.24) else 0.36);
        d.* = if (i % w < 30) 0.2 else 0.8;
    }
    for ([_]Options{ .{}, .{ .transport = 1 }, .{ .transport = 1, .transport_stage = .compete } }) |options| {
        const report = try solve(t.allocator, w, w, &rgb, &z, options, &ids, &kinds, &fit);
        try t.expectEqual(6, report.leaves);
        try t.expectEqual(2, report.owners);
        try t.expect(ids[0] != ids[30]);
        for (ids, 0..) |id, i| try t.expectEqual(ids[if (i % w < 30) 0 else 30], id);
    }
    try t.expectError(error.InvalidParameter, solve(t.allocator, w, w, &rgb, &z, .{ .transport = std.math.nan(f64) }, &ids, &kinds, &fit));
}

test "a full-frame copy of the scene prior falls back to constant patches" {
    const t = std.testing;
    const w = 60;
    const n = w * w;
    var rgb: [n]RGB = undefined;
    var z: [n]f32 = undefined;
    var ids: [n]u32 = undefined;
    var kinds: [n]u8 = undefined;
    var fit: [n]f32 = undefined;
    for (&rgb, &z, 0..) |*p, *d, i| {
        p.* = @splat(if (i / w / 5 % 2 == 0) @as(f32, 0.24) else 0.36);
        d.* = @floatCast(0.5 - 0.325 * basis(i, w, w)[2]);
    }
    const raw = try solve(t.allocator, w, w, &rgb, &z, .{ .scene_vertical = null }, &ids, &kinds, &fit);
    try t.expectEqual(1, raw.models[1]);
    const guarded = try solve(t.allocator, w, w, &rgb, &z, .{}, &ids, &kinds, &fit);
    try t.expect(guarded.prior_fallback and guarded.owners > 1);
    try t.expectEqual(guarded.owners, guarded.models[0]);
    var compare: [n]u32 = undefined;
    _ = try solve(t.allocator, w, w, &rgb, &z, .{ .max_kind = .constant }, &compare, &kinds, &fit);
    try t.expectEqualSlices(u32, &ids, &compare);
}

test "transport placement independently controls order and pruning" {
    var nodes: [3]Node = @splat(.{});
    for (&nodes) |*node| node.gram[0][0] = 1;
    for ([_]TransportStage{ .construction, .pruning, .both }) |stage| {
        var edges = [_]Edge{
            .{ .a = 0, .b = 1, .contrast = 0.25, .jump = 0, .adjustment = 0.5 },
            .{ .a = 0, .b = 1, .contrast = 0.25, .jump = 0, .adjustment = 0.5 },
            .{ .a = 0, .b = 2, .contrast = 0.3125, .jump = 0 },
        };
        const merged = coalesce(&edges, &nodes, stage);
        try std.testing.expectEqual(2, merged.len);
        const pruning_only = stage == .pruning;
        try std.testing.expectEqual(pruning_only, merged[0].b == 1);
        const edge = merged[if (pruning_only) 0 else 1];
        try std.testing.expectEqual(@as(f64, if (stage == .construction) 0.25 else 0.375), edge.pruningScore(&nodes, stage));
    }
}

test "local moves preserve bridges and singletons, including at the border" {
    const t = std.testing;
    const bridge = [_]u32{ 1, 1, 1, 0, 0, 0, 1, 1, 1 };
    try t.expect(!removable(&bridge, 3, 4));
    try t.expect(!removable(&bridge, 3, 1));
    try t.expect(removable(&bridge, 3, 3));
    const singleton = [_]u32{ 0, 1, 1, 1 };
    try t.expect(!removable(&singleton, 2, 0));
    try t.expect(!removable(&singleton, 2, 3));
    try t.expect(removable(&singleton, 2, 1));
}

test "boundary reassignment follows depth across a misplaced color boundary" {
    var nodes = [_]Node{ .{}, .{} };
    nodes[1].params[0] = 1;
    const rgb: [12]RGB = @splat(@splat(0.5));
    const depth = [_]f32{ 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1 };
    var ids = [_]u32{ 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1 };
    reassign(&nodes, &ids, &rgb, &depth, 4, .{ .reassign_passes = 4 });
    try std.testing.expectEqualSlices(u32, &[_]u32{ 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1 }, &ids);
}

test "perimeter guard ignores interior votes and protects both sides" {
    const t = std.testing;
    const tie = [_]u32{ 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1 };
    try t.expectEqual(none, frameOwner(&tie, 4));
    var nodes = [_]Node{ .{}, .{} };
    nodes[1].params[0] = 1;
    const rgb: [12]RGB = @splat(@splat(0.5));
    const initial = [_]u32{ 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0 };
    try t.expectEqual(0, frameOwner(&initial, 4));
    for ([_]f32{ 0, 1 }) |z| {
        var ids = initial;
        const depth: [12]f32 = @splat(z);
        reassign(&nodes, &ids, &rgb, &depth, 4, .{ .reassign_passes = 4 });
        try t.expectEqualSlices(u32, &initial, &ids);
    }
}
