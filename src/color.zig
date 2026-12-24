//! Borrowed, row-major planes. Strides count elements, not bytes.
const std = @import("std");

/// Straight-alpha sRGB in memory order R, G, B, A.
pub const Pixel = [4]u8;
pub const Depth = View([]const f32);
pub const Mask = View([]const u8);
pub const Target = View([]Pixel);

pub const Rect = struct { x: usize, y: usize, width: usize, height: usize };

fn View(comptime Slice: type) type {
    return struct {
        data: Slice,
        width: usize,
        height: usize,
        stride: usize,

        const Self = @This();

        pub fn validate(self: Self) !void {
            if (self.width == 0 or self.height == 0) return;
            if (self.stride < self.width) return error.InvalidStride;
            const last = try std.math.mul(usize, self.height - 1, self.stride);
            const required = try std.math.add(usize, last, self.width);
            if (required > self.data.len) return error.ShortBuffer;
        }

        /// The child borrows storage and keeps the parent's row stride.
        pub fn subview(self: Self, rect: Rect) !Self {
            try self.validate();
            if (rect.x > self.width or rect.width > self.width - rect.x or
                rect.y > self.height or rect.height > self.height - rect.y)
                return error.OutOfBounds;
            const empty = rect.width == 0 or rect.height == 0;
            const start = if (empty) 0 else rect.y * self.stride + rect.x;
            const len = if (empty) 0 else (rect.height - 1) * self.stride + rect.width;
            return .{
                .data = self.data[start..][0..len],
                .width = rect.width,
                .height = rect.height,
                .stride = self.stride,
            };
        }

        fn row(self: Self, y: usize) Slice {
            return self.data[y * self.stride ..][0..self.width];
        }
    };
}

test "views check both overflow paths and require no trailing padding" {
    const t = std.testing;
    var v = Depth{ .data = &.{ 0, 1, 99, 2, 3 }, .width = 2, .height = 2, .stride = 3 };
    const r = Rect{ .x = 1, .y = 0, .width = 1, .height = 2 };
    const col = try v.subview(r);
    try t.expectEqual(3, col.row(1)[0]);
    try t.expectError(error.OutOfBounds, v.subview(.{ .x = 1, .y = 0, .width = std.math.maxInt(usize), .height = 1 }));
    v.stride = 1;
    try t.expectError(error.InvalidStride, v.validate());
    v.stride = 4;
    try t.expectError(error.ShortBuffer, v.validate());
    v.stride = std.math.maxInt(usize);
    try t.expectError(error.Overflow, v.validate());
    v.height = 3;
    try t.expectError(error.Overflow, v.validate());
}
