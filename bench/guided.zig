//! Private test ABI. Callers supply correctly sized contiguous arrays.
const r = @import("relief").reconstruction;
const a = @import("std").heap.page_allocator;
const RGB = [3]f32;
const ok: [*:0]const u8 = "ok";
export fn guide(w: usize, h: usize, z: [*]const f32, m: [*]const f32, clicks: [*]const [4]f32, count: usize, radius: f32, affine: u8, out: [*]f32, v: [*]f32, errors: [*]f32) [*:0]const u8 {
    const n = w * h;
    var points: [r.guidance.max_anchors]r.guidance.Anchor = undefined;
    if (count > points.len) return "TooMany";
    for (points[0..count], clicks[0..count]) |*p, c| p.* = .{ .x = @intFromFloat(c[0]), .y = @intFromFloat(c[1]), .depth = c[2], .weight = c[3] };
    _ = r.guidance.solve(a, w, h, z[0..n], .{ .foreground = m[0..n], .anchors = points[0..count], .radius = radius, .model = if (affine != 0) .affine else .gaussian }, out[0..n], .{ .variance = v[0..n], .residual = errors[0..n] }) catch |e| return @errorName(e);
    return ok;
}
export fn pick(n: usize, v: [*]const f32, p: [*]const f32) usize {
    return (r.guidance.suggest(v[0..n], p[0..n]) catch null) orelse n;
}
export fn anatomy(w: usize, h: usize, z: [*]const f32, m: [*]const f32, params: [*]const [5]f32, count: usize, out: [*]f32) [*:0]const u8 {
    const n = w * h;
    const points = a.alloc(r.features.Feature, count) catch return "OutOfMemory";
    defer a.free(points);
    for (points, params[0..count]) |*p, c| p.* = .{ .x = c[0], .y = c[1], .sigma_x = c[2], .sigma_y = c[3], .projection = c[4] };
    r.features.solve(w, h, z[0..n], m[0..n], points, out[0..n]) catch |e| return @errorName(e);
    return ok;
}
export fn evidence(w: usize, h: usize, rgb: [*]const RGB, z: [*]const f32, m: [*]const f32, maps: [*]f32, out: [*]RGB) [*:0]const u8 {
    const n = w * h;
    _ = r.evidence.solve(a, w, h, rgb[0..n], z[0..n], m[0..n], .{ .residual = maps[0..n], .observability = maps[n .. 2 * n], .membership = maps[2 * n .. 3 * n], .ambiguity = maps[3 * n .. 4 * n] }, out[0..n]) catch |e| return @errorName(e);
    return ok;
}

export fn enclosure(w: usize, h: usize, ids: [*]const u32, prior: [*]const f32, out: [*]f32, s: [*]f32, stats: *[2]usize) [*:0]const u8 {
    const n = w * h;
    const report = r.enclosure.solve(a, w, h, ids[0..n], prior[0..n], out[0..n], s[0..n]) catch |e| return @errorName(e);
    stats.* = .{ report.runs, report.supported };
    return ok;
}

export fn ordinal(w: usize, h: usize, ids: [*]const u32, prior: [*]const f32, near: u32, far: u32, out: [*]f32) [*:0]const u8 {
    const n = w * h;
    _ = r.guidance.solve(a, w, h, prior[0..n], .{ .ownership = ids[0..n], .occlusions = &.{.{ .nearer = near, .farther = far }} }, out[0..n], .{}) catch |e| return @errorName(e);
    return ok;
}
