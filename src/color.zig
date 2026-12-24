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

        pub fn row(self: Self, y: usize) Slice {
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

pub const fit = @import("color/range.zig").fit;
pub const Fit = @import("color/range.zig").Fit;
pub const Range = @import("color/range.zig").Range;

test {
    _ = @import("color/range.zig");
}

/// Fixed bounds in source units. Increasing depth points away from the camera.
pub const Mapping = struct {
    near: f64,
    far: f64,
    constant: bool = false,
    reverse: bool = false,
    invalid: Pixel = .{ 0, 0, 0, 0 },

    pub fn validate(self: Mapping) !void {
        if (!std.math.isFinite(self.near) or !std.math.isFinite(self.far) or
            (if (self.constant) self.near != self.far else self.near >= self.far) or !std.math.isFinite(self.far - self.near))
            return error.InvalidRange;
    }

    /// Requires validated bounds and a finite sample.
    pub fn position(self: Mapping, depth: f64) f64 {
        const d = std.math.clamp(depth, self.near, self.far);
        const t: f64 = if (self.constant)
            (if (depth == self.near) 0.5 else if (depth < self.near) 0 else 1)
        else
            (d - self.near) / (self.far - self.near);
        return if (self.reverse) 1 - t else t;
    }
};

const Rgb = [3]u8;
pub const Preset = enum { inlet, grayscale };

/// Encoded sRGB interpolation on uniform stop intervals.
pub const Palette = struct {
    const last = 4095;
    table: [last + 1]Rgb,

    pub fn init(preset: Preset) Palette {
        const stops: []const Rgb = switch (preset) {
            .inlet => &.{
                .{ 255, 0, 0 },    .{ 204, 128, 61 }, .{ 128, 255, 128 },
                .{ 64, 102, 191 }, .{ 0, 0, 255 },
            },
            .grayscale => &.{ .{ 0, 0, 0 }, .{ 255, 255, 255 } },
        };
        var palette: Palette = undefined;
        for (&palette.table, 0..) |*rgb, i| {
            // Rational weights make the endpoint and tie rules exact.
            const scaled = i * (stops.len - 1);
            const k = @min(scaled / last, stops.len - 2);
            const w = scaled - k * last;
            for (rgb, stops[k], stops[k + 1]) |*channel, a, b| {
                channel.* = @intCast((a * (last - w) + b * w + last / 2) / last);
            }
        }
        return palette;
    }

    /// Sample a validated mapping for a legend or an individual pixel.
    pub fn sample(self: *const Palette, mapping: Mapping, depth: f64) Pixel {
        if (!std.math.isFinite(depth)) return mapping.invalid;
        const i: usize = @intFromFloat(mapping.position(depth) * last + 0.5);
        const rgb = self.table[i];
        return .{ rgb[0], rgb[1], rgb[2], 255 };
    }
};

/// Validate all inputs before writing. Target storage must not overlap inputs.
pub fn renderInto(depth: Depth, mask: ?Mask, target: Target, mapping: Mapping, palette: *const Palette) !void {
    try mapping.validate();
    try depth.validate();
    try target.validate();
    if (target.width != depth.width or target.height != depth.height) return error.ShapeMismatch;
    if (mask) |m| {
        try m.validate();
        if (m.width != depth.width or m.height != depth.height) return error.ShapeMismatch;
    }
    if (depth.width == 0) return;
    for (0..depth.height) |y| {
        const valid = if (mask) |m| m.row(y) else null;
        for (depth.row(y), target.row(y), 0..) |z, *out, x| {
            out.* = if (valid != null and valid.?[x] == 0) mapping.invalid else palette.sample(mapping, z);
        }
    }
}

test "fixed mapping, reversal, clipping, extreme and adjacent values" {
    const t = std.testing;
    const gray = Palette.init(.grayscale);
    var m = Mapping{ .near = 0, .far = 1 };
    for ([_]f32{ -1, 0, 0.5, 1, 2 }, [_]u8{ 0, 0, 128, 255, 255 }) |d, b| {
        try t.expectEqual(Pixel{ b, b, b, 255 }, gray.sample(m, d));
    }
    const inlet = Palette.init(.inlet);
    try t.expectEqual(Pixel{ 128, 255, 128, 255 }, inlet.sample(m, 0.5));
    m.reverse = true;
    try t.expectEqual(Pixel{ 0, 0, 255, 255 }, inlet.sample(m, 0));
    try t.expectEqual(Pixel{ 255, 0, 0, 255 }, inlet.sample(m, 1));
    const limit = std.math.floatMax(f32);
    m = .{ .near = -limit, .far = limit };
    try t.expectEqual(0.5, m.position(0));
    m = .{ .near = 1, .far = 1 + std.math.floatEps(f32) };
    try t.expectEqual(1, m.position(m.far));
}

test "dirty subview matches full frame with padded masks, invalid data and untouched sentinels" {
    const inf = std.math.inf(f32);
    const input = [_]f32{ 0, 0.1, 0.2, 0.3, 9, 0.4, -inf, inf, 0.7, 9, 0.8, std.math.nan(f32), 0.9, 1 };
    const d = Depth{ .data = &input, .width = 4, .height = 3, .stride = 5 };
    const mask = Mask{ .data = &.{ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1 }, .width = 4, .height = 3, .stride = 4 };
    const guard = Pixel{ 9, 8, 7, 6 };
    var a = [_]Pixel{guard} ** 18;
    var b = a;
    const full = Target{ .data = &a, .width = 4, .height = 3, .stride = 6 };
    var partial = full;
    partial.data = &b;
    const p = Palette.init(.inlet);
    const m = Mapping{ .near = 0, .far = 1, .invalid = .{ 1, 2, 3, 4 } };
    try renderInto(d, mask, full, m, &p);
    const r = Rect{ .x = 1, .y = 1, .width = 3, .height = 2 };
    try renderInto(try d.subview(r), try mask.subview(r), try partial.subview(r), m, &p);
    for (a, b, 0..) |all, part, i| {
        const x = i % 6;
        if (x >= 4) try std.testing.expectEqual(guard, all);
        if (i >= 6 and (x == 1 or x == 2)) try std.testing.expectEqual(m.invalid, all);
        try std.testing.expectEqual(if (i >= 6 and x >= 1 and x < 4) all else guard, part);
    }
}

test "failed validation is atomic and empty views are allowed" {
    const t = std.testing;
    var out = [_]Pixel{.{ 1, 2, 3, 4 }};
    const before = out;
    var d = Depth{ .data = &.{0}, .width = 1, .height = 1, .stride = 1 };
    var dst = Target{ .data = &out, .width = 1, .height = 1, .stride = 1 };
    const p = Palette.init(.inlet);
    const m = Mapping{ .near = 0, .far = 1 };
    for ([_]f64{ 0, -1, std.math.nan(f64), std.math.inf(f64) }) |far| {
        try t.expectError(error.InvalidRange, renderInto(d, null, dst, .{ .near = 0, .far = far }, &p));
    }
    dst.width = 0;
    try t.expectError(error.ShapeMismatch, renderInto(d, null, dst, m, &p));
    d.width = 0;
    try renderInto(d, null, dst, m, &p);
    try t.expectEqual(before, out);
}

test "nonzero mask accepts signed depths and zero uses the default transparent pixel" {
    const p = Palette.init(.grayscale);
    const m = Mapping{ .near = -1, .far = 1 };
    const d = Depth{ .data = &.{ -1, 0, 1 }, .width = 3, .height = 1, .stride = 3 };
    var pixels = [_]Pixel{.{ 7, 7, 7, 7 }} ** 3;
    const target = Target{ .data = &pixels, .width = 3, .height = 1, .stride = 3 };
    var mask = Mask{ .data = &.{ 255, 2, 0 }, .width = 2, .height = 1, .stride = 3 };
    const before = pixels;
    try std.testing.expectError(error.ShapeMismatch, renderInto(d, mask, target, m, &p));
    try std.testing.expectEqual(before, pixels);
    mask.width = 3;
    try renderInto(d, mask, target, m, &p);
    try std.testing.expectEqual([_]Pixel{
        .{ 0, 0, 0, 255 },
        .{ 128, 128, 128, 255 },
        .{ 0, 0, 0, 0 },
    }, pixels);
}
