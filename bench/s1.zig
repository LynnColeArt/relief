//! Test-only bridge. The caller supplies contiguous, correctly sized planes.
const r = @import("relief").reconstruction;
const alloc = @import("std").heap.page_allocator;

export fn ordered(w: usize, h: usize, ids: [*]const u32, count: usize, vertical: f32, out: [*]f32, stats: *[2]usize) [*:0]const u8 {
    const n = w * h;
    const prior = alloc.alloc(f32, n) catch return "OutOfMemory";
    defer alloc.free(prior);
    const report = r.scene.order(alloc, w, h, ids[0..n], count, vertical, out[0..n], prior) catch |e| return @errorName(e);
    stats.* = .{ report.junctions, report.conflicts };
    return "ok";
}

export fn relations(w: usize, h: usize, ids: [*]const u32, base: [*]const f32, pairs: [*]const [2]u32, count: usize, out: [*]f32) [*:0]const u8 {
    const n = w * h;
    const edges = alloc.alloc(r.guidance.Occlusion, count) catch return "OutOfMemory";
    defer alloc.free(edges);
    for (edges, pairs[0..count]) |*e, p| e.* = .{ .nearer = p[0], .farther = p[1] };
    _ = r.guidance.solve(alloc, w, h, base[0..n], .{ .ownership = ids[0..n], .occlusions = edges }, out[0..n], .{}) catch |e| return @errorName(e);
    return "ok";
}
