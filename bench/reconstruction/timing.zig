//! End-to-end single-thread, bounded-work benchmark.
const std = @import("std");
const relief = @import("relief");
const c = relief.color;
const d = relief.reconstruction.dense;
const Io = std.Io;
fn now(io: Io) Io.Timestamp {
    return Io.Clock.awake.now(io);
}
fn elapsed(io: Io, t: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t.durationTo(now(io)).toNanoseconds())) / 1e6;
}
fn run(io: Io, width: usize, height: usize, fused: bool) !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const n = width * height;
    const image = try a.alloc(f64, n);
    const z = try a.alloc(f32, n);
    const dst = try a.alloc(c.Pixel, n);
    const storage = try a.alloc(u64, (try d.workspaceBytes(n) + 7) / 8);
    const palette = c.Palette.init(.inlet);
    const grid = d.Grid{ .domain = .{ .width = width, .height = height, .periodic = true }, .cam = .{ .pitch_x = 1, .pitch_y = 1 } };
    const file = try Io.Dir.cwd().createFile(io, "zig-out/timing.rgba", .{ .exclusive = true });
    defer Io.Dir.cwd().deleteFile(io, "zig-out/timing.rgba") catch {};
    defer file.close(io);
    const l = d.Model{ .light = .{ 0.6, 0, -0.8 }, .albedo = 0.6 };
    const steps = 5;
    var timings: [steps][5]f64 = undefined;
    var report: d.Report = undefined;
    var error2: f64 = 0;
    const k = std.math.pi / 8.0;
    for (0..steps + 1) |trial| {
        var t = now(io);
        for (image, 0..) |*v, i| {
            const p = -0.05 * k * @sin(k * @as(f64, @floatFromInt(i % width)));
            v.* = 0.6 * (0.8 + 0.6 * p) / @sqrt(1 + p * p);
        }
        const generate = elapsed(io, t);
        t = now(io);
        var solver = try d.Solver.init(grid, std.mem.sliceAsBytes(storage));
        report = try solver.solve(.{ .model = l, .image = image }, .{ .outer = 1, .inner = 3, .fused = fused }, null);
        const estimate = elapsed(io, t);
        t = now(io);
        error2 = 0;
        for (solver.heights(), z, 0..) |h, *v, i| {
            const e = h - 0.05 * @cos(k * @as(f64, @floatFromInt(i % width)));
            error2 += e * e;
            v.* = @floatCast(h);
        }
        const score = elapsed(io, t);
        t = now(io);
        try c.renderInto(.{ .data = z, .width = width, .height = height, .stride = width }, null, .{ .data = dst, .width = width, .height = height, .stride = width }, .{ .near = -0.05, .far = 0.05 }, &palette);
        const color = elapsed(io, t);
        t = now(io);
        try file.writePositionalAll(io, std.mem.sliceAsBytes(dst), 0);
        if (trial > 0) timings[trial - 1] = .{ generate, estimate, score, color, elapsed(io, t) };
    }
    std.debug.print("{d}x{d} bytes={d} hash={x} accepted={d} pcg={d} applications={d} status={s} rmse={d:.6}\n", .{ width, height, try d.workspaceBytes(n), std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(image)), report.accepted, report.iterations, report.applications, @tagName(report.status), @sqrt(error2 / @as(f64, @floatFromInt(n))) });
    for ([_][]const u8{ "generate", "estimate", "score", "color", "write" }, 0..) |label, j| {
        var values: [steps]f64 = undefined;
        for (&values, timings) |*v, row| v.* = row[j];
        std.mem.sort(f64, &values, {}, std.sort.asc(f64));
        std.debug.print("{s} median={d:.3} p95={d:.3} ms\n", .{ label, values[2], values[4] });
    }
}
pub fn main(init: std.process.Init) !void {
    const dir = Io.Dir.cwd();
    try dir.createDirPath(init.io, "zig-out");
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var fused = true;
    var quick = false;
    for (args[1..]) |arg| {
        if (std.mem.eql(u8, arg, "--reference")) fused = false else if (std.mem.eql(u8, arg, "--quick")) quick = true else return error.UnknownOption;
    }
    try run(init.io, 256, 256, fused);
    if (!quick) {
        try run(init.io, 1920, 1080, fused);
        try run(init.io, 3840, 2160, fused);
    }
}
