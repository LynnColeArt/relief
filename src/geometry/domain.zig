//! Surface topology only. Data availability belongs to the measurement rows.
const std = @import("std");
const plane = @import("../plane.zig");
pub const Mask = plane.View([]const u8);
pub const Axis = enum { x, y };

pub const Domain = struct {
    width: usize,
    height: usize,
    /// Full rectangular torus for controlled periodic experiments.
    periodic: bool = false,
    support: ?Mask = null,
    right: ?Mask = null,
    down: ?Mask = null,

    pub fn validate(self: Domain) !usize {
        if (self.periodic and (self.width < 3 or self.height < 3 or
            self.support != null or self.right != null or self.down != null)) return error.InvalidPeriodicDomain;
        const n = try std.math.mul(usize, self.width, self.height);
        for ([_]?Mask{ self.support, self.right, self.down }) |maybe| if (maybe) |v| try self.checkShape(v);
        return n;
    }

    pub fn checkShape(self: Domain, v: anytype) !void {
        if (v.width != self.width or v.height != self.height) return error.ShapeMismatch;
        try v.validate();
    }

    pub fn checkOutput(self: Domain, out: anytype) !void {
        for ([_]?Mask{ self.support, self.right, self.down }) |maybe| if (maybe) |v| try plane.disjoint(out, v.data);
    }

    fn allows(self: Domain, mask: ?Mask, i: usize) bool {
        const m = mask orelse return true;
        if (m.stride == self.width) return m.data[i] != 0;
        return m.row(i / self.width)[i % self.width] != 0;
    }

    /// All indices are logical raster indices, independent of row pitch.
    pub fn contains(self: Domain, i: usize) bool {
        return self.allows(self.support, i);
    }

    /// Both endpoints must be supported. Permissions are stored at the origin.
    pub fn next(self: Domain, i: usize, axis: Axis) ?usize {
        if (self.periodic) return switch (axis) {
            .x => if (i % self.width == self.width - 1) i - (self.width - 1) else i + 1,
            .y => if (i >= self.width * (self.height - 1)) i % self.width else i + self.width,
        };
        if (!self.contains(i)) return null;
        const j = switch (axis) {
            .x => if (i % self.width + 1 < self.width and self.allows(self.right, i)) i + 1 else return null,
            .y => if (i < self.width * (self.height - 1) and self.allows(self.down, i)) i + self.width else return null,
        };
        return if (self.contains(j)) j else null;
    }

    /// D always points along the positive axis, including backward fallback.
    pub fn difference(self: Domain, i: usize, axis: Axis) ?[2]usize {
        if (self.next(i, axis)) |j| return .{ i, j };
        const prev = switch (axis) {
            .x => if (i % self.width > 0) i - 1 else return null,
            .y => if (i >= self.width) i - self.width else return null,
        };
        return if (self.next(prev, axis) != null) .{ prev, i } else null;
    }
};
