//! A signed three-wave relief, two independent offsets and one missing patch.
const std = @import("std");
const g = @import("relief").geometry;
const side = 384;
const n = side * side;
const pitch = @as(f64, 32) / side;

fn square(v: f64) f64 {
    return v * v;
}
fn coord(i: usize) f64 {
    return (@as(f64, @floatFromInt(i)) + 0.5) / side;
}
fn plane(comptime T: type, data: anytype) T {
    return .{ .data = data, .width = side, .height = side, .stride = side };
}
pub fn sheet(x: f64, y: f64) bool {
    return x > 0.56 + 0.12 * @sin(5 * y + 0.6) - 0.14 * (y - 0.5);
}
pub fn wave(x: f64, y: f64) f64 {
    const tau = 2 * std.math.pi;
    return 0.36 * @cos(tau * 4 * x + 0.72) + 0.19 * @cos(tau * (x + 3 * y) + 0.1) + 0.11 * @cos(tau * (-6 * x + y) + 1.3);
}

fn byte(w: *std.Io.Writer, v: f64) !void {
    const u: u8 = @intFromFloat(@round(255 * std.math.clamp(v, 0, 1)));
    const digits = "0123456789abcdef";
    try w.writeAll(&.{ digits[u >> 4], digits[u & 15] });
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const z = try alloc.alloc(f64, n);
    const mask = try alloc.alloc(u8, n);
    const right = try alloc.alloc(u8, n);
    const down = try alloc.alloc(u8, n);
    for (z, 0..) |*value, i| {
        const x = coord(i % side);
        const y = coord(i / side);
        const back = sheet(x, y);
        value.* = wave(x, y) + if (back) @as(f64, 0.6) else -0.6;
        mask[i] = @intFromBool(square(x - 0.26) + square(y - 0.34) > square(0.085));
        right[i] = @intFromBool(back == sheet(coord(i % side + 1), y));
        down[i] = @intFromBool(back == sheet(x, coord(i / side + 1)));
    }
    const cam = g.Camera{ .pitch_x = pitch, .pitch_y = pitch };
    const out = g.Normals{
        .x = plane(g.Field, try alloc.alloc(f64, n)),
        .y = plane(g.Field, try alloc.alloc(f64, n)),
        .z = plane(g.Field, try alloc.alloc(f64, n)),
        .valid = plane(g.Validity, try alloc.alloc(u8, n)),
    };
    const labels = try alloc.alloc(usize, n);
    const groups = try alloc.alloc(g.Component, n);
    const dir = std.Io.Dir.cwd();
    try dir.createDirPath(init.io, "zig-out");
    const file = try dir.createFile(init.io, "zig-out/geometry.html", .{});
    defer file.close(init.io);
    var buffer: [65536]u8 = undefined;
    var stream = file.writer(init.io, &buffer);
    const w = &stream.interface;
    try w.print("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width, initial-scale=1'><script>const side={d},depth='", .{side});
    for (z, mask) |value, valid| try byte(w, if (valid == 0) 0 else 0.5 + value / 2.6);
    try w.writeAll("',cases=[");
    var dom = g.Domain{ .width = side, .height = side, .support = plane(g.Mask, mask) };
    for ([_]bool{ false, true }) |cut| {
        if (cut) {
            dom.right = plane(g.Mask, right);
            dom.down = plane(g.Mask, down);
        }
        const valid = try g.normalsInto(cam, dom, plane(g.Height, z), out);
        const graph = try g.Operator.init(.G, cam, dom);
        const gauge = try g.Gauge.initInto(graph, null, null, labels, groups);
        const k = try g.Operator.init(.K, cam, dom);
        if (gauge.components.len != 1 + @as(usize, @intFromBool(cut))) return error.UnexpectedConnectivity;
        try w.print("{{valid:{d},parts:{d},edges:{d},curvature:{d},rgb:'", .{ valid, gauge.components.len, graph.rows, k.rows });
        for (out.valid.data, 0..) |ok, i| {
            if (ok == 0) {
                try w.writeAll("000000");
                continue;
            }
            try byte(w, 0.5 + 0.5 * out.x.data[i]);
            try byte(w, 0.5 + 0.5 * out.y.data[i]);
            try byte(w, 0.5 - 0.5 * out.z.data[i]);
        }
        try w.writeAll("'},");
    }
    try w.writeAll("];</script>\n");
    try w.writeAll(@embedFile("geometry.html"));
    try w.flush();
    std.debug.print("zig-out/geometry.html\n", .{});
}
