//! Orientation-neutral, soft enclosure evidence on an existing partition.
//! A larger owner resuming on both sides of a scanline run may pass behind it.
const std = @import("std");
const disjoint = @import("../plane.zig").disjoint;
const Region = struct { area: usize = 0, votes: f64 = 0, against: f64 = 0 };
pub const Report = struct { runs: usize = 0, supported: usize = 0 };
fn f(x: usize) f64 {
    return @floatFromInt(x);
}

fn scan(ids: []const u32, regions: []Region, start: usize, stride: usize, len: usize, report: *Report) void {
    var left: usize = 0;
    while (left < len) {
        const id = ids[start + left * stride];
        var right = left + 1;
        while (right < len and ids[start + right * stride] == id) right += 1;
        // Look past thin contours and small fragments. Count a run once.
        for ([_]usize{ 0, 2, 6, 14, 30 }) |gap| {
            if (left <= gap or right + gap >= len) break;
            const back = ids[start + (left - 1 - gap) * stride];
            if (back == id or back != ids[start + (right + gap) * stride] or regions[back].area <= regions[id].area) continue;
            const weight = f(right - left) / (1 + f(gap) / 8);
            regions[id].votes += weight;
            regions[back].against += weight;
            report.runs += 1;
            break;
        }
        left = right;
    }
}

/// Pass scene.solve's distance with vertical=0 to retain T-junction evidence.
/// support measures the fraction of run length with a returning surround.
pub fn solve(a: std.mem.Allocator, w: usize, h: usize, ids: []const u32, prior: []const f32, out: []f32, support: []f32) !Report {
    const n = try std.math.mul(usize, w, h);
    if (n == 0 or ids.len != n or prior.len != n or out.len != n or support.len != n) return error.InvalidShape;
    for ([_][]f32{ out, support }) |dst| {
        try disjoint(ids, dst);
        try disjoint(prior, dst);
    }
    try disjoint(out, support);
    const last: usize = std.mem.max(u32, ids);
    if (last >= n) return error.InvalidOwner;
    const regions = try a.alloc(Region, last + 1);
    defer a.free(regions);
    @memset(regions, .{});
    for (ids, prior) |id, z| {
        if (!(z >= 0 and z <= 1)) return error.InvalidDepth;
        regions[id].area += 1;
    }
    var report = Report{};
    for (0..h) |y| scan(ids, regions, y * w, 1, w, &report);
    for (0..w) |x| scan(ids, regions, x, w, h, &report);
    for (ids, prior, out, support) |id, z, *dst, *s| {
        const r = regions[id];
        const score = r.votes / (2 * f(r.area) + r.against);
        s.* = @floatCast(score);
        if (score > 0) report.supported += 1;
        dst.* = @max(0, z - 0.2 * s.*);
    }
    return report;
}

test "a surrounded island advances and a plain split abstains" {
    const t = std.testing;
    const z: [9]f32 = @splat(0.5);
    var out: [9]f32 = undefined;
    var s: [9]f32 = undefined;
    const r = try solve(t.allocator, 3, 3, &.{ 0, 0, 0, 0, 1, 0, 0, 0, 0 }, &z, &out, &s);
    try t.expect(r.runs == 2 and r.supported == 1 and out[4] < 0.31 and s[4] == 1);
    _ = try solve(t.allocator, 3, 3, &.{ 0, 0, 0, 1, 1, 1, 1, 1, 1 }, &z, &out, &s);
    try t.expectEqualSlices(f32, &z, &out);
}
