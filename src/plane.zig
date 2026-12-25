//! Borrowed row-major views. Strides are in elements, including row padding.
const std = @import("std");

pub const Rect = struct { x: usize, y: usize, width: usize, height: usize };

pub fn View(comptime Slice: type) type {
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

        pub fn row(self: Self, y: usize) Slice {
            if (self.width == 0) return self.data[0..0];
            return self.data[y * self.stride ..][0..self.width];
        }
    };
}

/// Conservative for strided views. Include inter-row padding in the span.
pub fn disjoint(a: anytype, b: anytype) !void {
    if (a.len == 0 or b.len == 0) return;
    const p = @intFromPtr(a.ptr);
    const q = @intFromPtr(b.ptr);
    const first = std.mem.sliceAsBytes(a).len;
    const second = std.mem.sliceAsBytes(b).len;
    if (if (p <= q) q - p < first else p - q < second) return error.OverlappingBuffers;
}
