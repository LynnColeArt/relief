//! Paired rendering of decoded, packed white-near bytes. See docs/performance.md.
const std = @import("std");
const c = @import("relief").color;
const clock = std.Io.Clock.cpu_thread;
const Mode = enum { vector, fresh, reused };

noinline fn setup(mapping: c.Mapping, palette: *const c.Palette) !c.ByteTable {
    return c.ByteTable.init(.white_near, mapping, palette);
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);
    if (args.len != 3) return error.ExpectedWidthAndRawByteFile;
    const width = try std.fmt.parseInt(usize, args[1], 10);
    const codes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[2], alloc, .limited(128 * 1024 * 1024));
    if (width == 0 or codes.len == 0 or codes.len % width != 0) return error.InvalidDimensions;
    const height = codes.len / width;
    const floats = try alloc.alloc(f32, codes.len);
    for (codes, floats) |q, *z| z.* = @as(f32, @floatFromInt(255 - q)) / 255;
    const depth = c.Depth{ .data = floats, .width = width, .height = height, .stride = width };
    const bytes = c.ByteDepth{ .data = codes, .width = width, .height = height, .stride = width };
    const dst = c.Target{ .data = try alloc.alloc(c.Pixel, codes.len), .width = width, .height = height, .stride = width };
    const ref = try alloc.alloc(c.Pixel, codes.len);
    const palette = c.Palette.init(.inlet);
    std.debug.print("width,height,points,round,vector_ns,fresh_ns,reused_ns,setup_ns,wyhash\n", .{});
    for ([_]usize{ 4, 16, 64, 256, 1024 }) |n| {
        var points: [1024]c.Point = undefined;
        for (points[0..n], 0..) |*p, i| {
            const x = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n - 1));
            p.* = .{ .x = x, .y = x * x };
        }
        const mapping = c.Mapping{ .near = 0, .far = 1, .transfer = .{ .custom = points[0..n] } };
        const table = try setup(mapping, &palette);
        for (floats, ref) |z, *pixel| pixel.* = palette.sample(mapping, z);
        const expected = std.mem.sliceAsBytes(ref);
        const hash = std.hash.Wyhash.hash(0, expected);
        const modes = [_]Mode{ .vector, .fresh, .reused };
        for (0..24) |i| {
            var times: [modes.len]i64 = undefined;
            for (0..modes.len) |j| {
                const k = (i + j) % modes.len;
                const start = clock.now(init.io);
                switch (modes[k]) {
                    .vector => try c.renderInto(depth, null, dst, mapping, &palette),
                    .fresh => try c.renderBytesInto(bytes, null, dst, .white_near, mapping, &palette),
                    .reused => try table.renderInto(bytes, null, dst),
                }
                times[k] = @intCast(start.durationTo(clock.now(init.io)).toNanoseconds());
                if (!std.mem.eql(u8, std.mem.sliceAsBytes(dst.data), expected)) return error.PixelMismatch;
            }
            const start = clock.now(init.io);
            for (0..64) |_| {
                const fresh = try setup(mapping, &palette);
                std.mem.doNotOptimizeAway(&fresh);
            }
            const ns = @divTrunc(start.durationTo(clock.now(init.io)).toNanoseconds(), 64);
            if (i >= 3) std.debug.print("{d},{d},{d},{d},{d},{d},{d},{d},{x}\n", .{ width, height, n, i - 3, times[0], times[1], times[2], ns, hash });
        }
    }
}
