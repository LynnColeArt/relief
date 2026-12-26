//! Fixed-size demonstration of the library, compiled for wasm32-freestanding.
const std = @import("std");
const g = @import("relief").reconstruction.guidance;
const w = 192;
const n = w * w;
var buffers: [7][n]f32 = undefined;
var scratch: [n * 8 + 32]u8 = undefined;
export fn address() usize {
    return @intFromPtr(&buffers);
}
export fn update(len: usize, affine: bool) usize {
    var points: [16]g.Anchor = undefined;
    if (len > points.len) return n + 1;
    for (points[0..len], 0..) |*p, i| {
        const index: usize = @intFromFloat(buffers[6][2 * i]);
        p.* = .{ .x = index % w, .y = index / w, .depth = buffers[6][2 * i + 1], .weight = 0.12 };
    }
    var a = std.heap.FixedBufferAllocator.init(&scratch);
    const c = g.Constraints{ .foreground = &buffers[1], .anchors = points[0..len], .radius = 36, .model = if (affine) .affine else .gaussian };
    _ = g.solve(a.allocator(), w, w, &buffers[0], c, &buffers[2], .{ .variance = &buffers[3], .residual = &buffers[4] }) catch return n + 1;
    return (g.suggest(&buffers[3], &buffers[5]) catch return n + 1) orelse n;
}
