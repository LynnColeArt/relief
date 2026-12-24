const std = @import("std");
const color = @import("relief").color;
const lake = @import("lake.zig");
const side = 1024;
const mapping = color.Mapping{ .near = 0, .far = 1 };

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
    const inlet = color.Palette.init(.inlet);
    const gray = color.Palette.init(.grayscale);
    try color.renderInto(depth, null, target, mapping, &gray);
    try writePpm(init.io, "grayscale", side, pixels);
    try color.renderInto(depth, null, target, mapping, &inlet);
    try writePpm(init.io, "inlet", side, pixels);
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(original), std.mem.sliceAsBytes(z))) return error.DepthModified;

    // A brush changes only this rectangle. Compare the entire buffer to a fresh render.
    const rect = color.Rect{ .x = 411, .y = 702, .width = 91, .height = 37 };
    for (rect.y..rect.y + rect.height) |y| @memset(z[y * side + rect.x ..][0..rect.width], 0.12);
    try color.renderInto(try depth.subview(rect), null, try target.subview(rect), mapping, &inlet);
    var check = target;
    check.data = try alloc.alloc(color.Pixel, z.len);
    try color.renderInto(depth, null, check, mapping, &inlet);
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(pixels), std.mem.sliceAsBytes(check.data))) return error.DirtyRenderMismatch;

    const strip = pixels[0 .. side * 32];
    for (strip, 0..) |*p, i| p.* = inlet.sample(mapping, @as(f64, @floatFromInt(i % side)) / (side - 1));
    try writePpm(init.io, "legend", side, strip);
    std.debug.print("Inlet   near → far     RGB\n", .{});
    for (0..5) |i| {
        const d = @as(f64, @floatFromInt(i)) / 4;
        const p = inlet.sample(mapping, d);
        std.debug.print("{d:.2}                   {d} {d} {d}\n", .{ d, p[0], p[1], p[2] });
    }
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
