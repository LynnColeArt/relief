const std = @import("std");
const c = @import("../color.zig");
const t = std.testing;

test "byte rendering matches scalar sampling for every code, encoding and reversal" {
    var palette: c.Palette = undefined;
    for (&palette.table, 0..) |*rgb, i| rgb.* = .{ @truncate(i), @truncate(i >> 8), 42 };
    var codes: [256]u8 = undefined;
    for (&codes, 0..) |*code, i| code.* = @intCast(i);
    const input = c.ByteDepth{ .data = &codes, .width = 256, .height = 1, .stride = 256 };
    var pixels: [256]c.Pixel = undefined;
    const target = c.Target{ .data = &pixels, .width = 256, .height = 1, .stride = 256 };
    const points = [_]c.Point{ .{ .x = 0, .y = 0 }, .{ .x = 0.3, .y = 0.8 }, .{ .x = 1, .y = 1 } };
    var cdf = c.Cdf{ .near = 0, .far = 1 };
    for (&cdf.counts, 0..) |*count, i| count.* = i % 11;
    try cdf.finish();
    const exact = @as(f32, 1) / 255;
    for ([_]c.Mapping{
        .{ .near = 0, .far = 1 },
        .{ .near = 0.12, .far = 0.76, .transfer = .{ .gamma = 2.2 } },
        .{ .near = 0.01, .far = 1, .transfer = .log_depth },
        .{ .near = 0.01, .far = 1, .transfer = .inverse_depth },
        .{ .near = 0, .far = 1, .transfer = .{ .custom = &points } },
        .{ .near = 0, .far = 1, .transfer = .{ .equalized = &cdf } },
        // Equality at code 254 catches both f64 normalization and subtraction after division.
        .{ .near = exact, .far = exact, .constant = true },
    }) |mapping| {
        for ([_]bool{ false, true }) |reverse| {
            var m = mapping;
            m.reverse = reverse;
            m.invalid = .{ 9, 8, 7, 6 };
            for ([_]c.ByteEncoding{ .white_near, .black_near }) |encoding| {
                try c.renderBytesInto(input, null, target, encoding, m, &palette);
                for (0..256) |i| {
                    const d = @as(f32, @floatFromInt(i)) / 255;
                    try t.expectEqual(palette.sample(m, d), pixels[if (encoding == .white_near) 255 - i else i]);
                }
            }
        }
    }
}

test "byte tables own their colors and respect masks, subviews and independent strides" {
    var p = c.Palette.init(.spectral);
    const m = c.Mapping{ .near = 0.01, .far = 1, .transfer = .log_depth, .invalid = .{ 1, 2, 3, 4 } };
    const table = try c.ByteTable.init(.white_near, m, &p);
    const far = p.sample(m, 1);
    @memset(&p.table, .{ 0, 0, 0 });
    const input = c.ByteDepth{ .data = &.{ 1, 0, 255, 9, 1, 0, 0 }, .width = 3, .height = 2, .stride = 4 };
    const mask = c.Mask{ .data = &.{ 0, 2, 1, 0, 0, 255 }, .width = 3, .height = 2, .stride = 3 };
    const guard: c.Pixel = .{ 9, 9, 9, 9 };
    var pixels: [8]c.Pixel = @splat(guard);
    const target = c.Target{ .data = &pixels, .width = 3, .height = 2, .stride = 5 };
    const r = c.Rect{ .x = 1, .y = 0, .width = 2, .height = 2 };
    try table.renderInto(try input.subview(r), try mask.subview(r), try target.subview(r));
    try t.expectEqual([_]c.Pixel{ guard, far, m.invalid, guard, guard, guard, m.invalid, far }, pixels);
}

test "invalid byte jobs leave the entire target alone" {
    const p = c.Palette.init(.inlet);
    var d = c.ByteDepth{ .data = &.{0}, .width = 1, .height = 1, .stride = 1 };
    var pixels = [_]c.Pixel{.{ 9, 8, 7, 6 }};
    const dst = c.Target{ .data = &pixels, .width = 1, .height = 1, .stride = 1 };
    try t.expectError(error.InvalidRange, c.renderBytesInto(d, null, dst, .white_near, .{ .near = 1, .far = 0 }, &p));
    const table = try c.ByteTable.init(.black_near, .{ .near = 0, .far = 1 }, &p);
    d.stride = 0;
    try t.expectError(error.InvalidStride, table.renderInto(d, null, dst));
    d.width = 0;
    try t.expectError(error.ShapeMismatch, table.renderInto(d, null, dst));
    try t.expectError(error.ShapeMismatch, table.renderInto(.{ .data = &.{0}, .width = 1, .height = 1, .stride = 1 }, d, dst));
    try t.expectEqual(c.Pixel{ 9, 8, 7, 6 }, pixels[0]);
}
