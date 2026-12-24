const std = @import("std");
const color = @import("relief").color;
const lake = @import("lake.zig");
const side = 1024;
// The same unequal stop intervals expose differences between interpolation spaces.
const ember = [_]color.Stop{
    .{ .position = 0, .rgb = .{ 27, 15, 61 } },
    .{ .position = 0.36, .rgb = .{ 226, 60, 93 } },
    .{ .position = 0.72, .rgb = .{ 255, 219, 133 } },
    .{ .position = 1, .rgb = .{ 21, 46, 96 } },
};

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    try std.Io.Dir.cwd().createDirPath(init.io, "zig-out");
    const z = try alloc.alloc(f32, side * side);
    const pixels = try alloc.alloc(color.Pixel, z.len);
    const depth = color.Depth{ .data = z, .width = side, .height = side, .stride = side };
    const target = color.Target{ .data = pixels, .width = side, .height = side, .stride = side };
    const columns = try alloc.alloc(lake.Column, side);
    for (columns, 0..) |*column, x| column.* = lake.Column.init(center(x));
    for (0..side) |y| {
        for (columns, 0..) |column, x| {
            const s = column.sample(center(x), center(y));
            const i = y * side + x;
            z[i] = s.depth;
            pixels[i] = .{ @truncate(s.paint >> 16), @truncate(s.paint >> 8), @truncate(s.paint), 255 };
        }
    }
    try writePpm(init.io, "lake", side, pixels);
    const original = try alloc.dupe(f32, z);
    // Use a shared fixed range to preserve the original Inlet demonstration.
    const mapping = (try color.fit(depth, null, .{ .fixed = .{ .near = 0, .far = 1 } })).mapping;
    const inlet = color.Palette.init(.inlet);
    inline for (std.enums.values(color.Preset)) |preset| {
        if (preset != .inlet) {
            const palette = color.Palette.init(preset);
            try render(init.io, @tagName(preset), depth, target, mapping, &palette);
        }
    }
    inline for (std.enums.values(color.Space)) |space| {
        const palette = try color.Palette.custom(&ember, space);
        try render(init.io, "ember-" ++ @tagName(space), depth, target, mapping, &palette);
    }
    try transferStudy(init.io, alloc, depth, target, &inlet);
    // Leave Inlet in the target for the partial redraw check below.
    try render(init.io, "inlet", depth, target, mapping, &inlet);
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(original), std.mem.sliceAsBytes(z))) return error.DepthModified;

    // A brush changes only this rectangle. Compare the entire buffer to a fresh render.
    const rect = color.Rect{ .x = 411, .y = 702, .width = 91, .height = 37 };
    for (rect.y..rect.y + rect.height) |y| @memset(z[y * side + rect.x ..][0..rect.width], 0.12);
    try color.renderInto(try depth.subview(rect), null, try target.subview(rect), mapping, &inlet);
    var check = target;
    check.data = try alloc.alloc(color.Pixel, z.len);
    try color.renderInto(depth, null, check, mapping, &inlet);
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(pixels), std.mem.sliceAsBytes(check.data))) return error.DirtyRenderMismatch;

    std.debug.print("Inlet   near → far     RGB\n", .{});
    for (0..5) |i| {
        const d = @as(f64, @floatFromInt(i)) / 4;
        const p = inlet.sample(mapping, d);
        std.debug.print("{d:.2}                   {d} {d} {d}\n", .{ d, p[0], p[1], p[2] });
    }
}

// Positive illustrative distances allow every transfer to share the same field.
fn transferStudy(io: std.Io, alloc: std.mem.Allocator, source: color.Depth, target: color.Target, palette: *const color.Palette) !void {
    const scaled = try alloc.alloc(f32, source.data.len);
    defer alloc.free(scaled);
    for (scaled, source.data) |*d, z| d.* = 1 + 8 * z;
    var depth = source;
    depth.data = scaled;
    const range = color.Range{ .fixed = .{ .near = 1, .far = 9 } };
    const ridge_curve = [_]color.Point{
        .{ .x = 0, .y = 0 },       .{ .x = 0.58, .y = 0.23 },
        .{ .x = 0.87, .y = 0.40 }, .{ .x = 1, .y = 1 },
    };
    const curves = [_]color.Transfer{ .linear, .{ .gamma = 2 }, .log_depth, .inverse_depth, .{ .custom = &ridge_curve } };
    inline for (curves) |curve| {
        const fitted = try color.fitWithTransfer(depth, null, range, curve);
        try render(io, "transfer-" ++ @tagName(curve), depth, target, fitted.mapping, palette);
    }
    var cdf: color.Cdf = undefined;
    const fitted = try color.equalize(depth, null, range, &cdf);
    try render(io, "transfer-equalized", depth, target, fitted.mapping, palette);
}

fn render(io: std.Io, comptime name: []const u8, depth: color.Depth, target: color.Target, mapping: color.Mapping, palette: *const color.Palette) !void {
    const strip = target.data[0 .. side * 32];
    for (strip, 0..) |*p, i| {
        const t = @as(f64, @floatFromInt(i % side)) / (side - 1);
        p.* = palette.sample(mapping, mapping.near + t * (mapping.far - mapping.near));
    }
    try writePpm(io, if (comptime std.mem.eql(u8, name, "inlet")) "legend" else name ++ "-legend", side, strip);
    try color.renderInto(depth, null, target, mapping, palette);
    try writePpm(io, name, side, target.data);
}

fn center(i: usize) f64 {
    return (@as(f64, @floatFromInt(i)) + 0.5) / side;
}

// P6 has no alpha. Composite transparent invalid pixels over black.
fn writePpm(io: std.Io, comptime name: []const u8, width: usize, pixels: []const color.Pixel) !void {
    const file = try std.Io.Dir.cwd().createFile(io, "zig-out/" ++ name ++ ".ppm", .{});
    defer file.close(io);
    var buf: [16384]u8 = undefined;
    var stream = file.writer(io, &buf);
    const w = &stream.interface;
    try w.print("P6\n{d} {d}\n255\n", .{ width, pixels.len / width });
    for (pixels) |pixel| {
        for (pixel[0..3]) |c| try w.writeByte(@intCast((@as(u16, c) * pixel[3] + 127) / 255));
    }
    try w.flush();
}
