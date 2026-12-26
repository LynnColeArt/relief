//! Packed f64 input and depth, RGB f32 normals and scalar f32 absolute error.
//! The caller owns all planes. Each call has its own solver and workspace.
const std = @import("std");
const dense = @import("relief").reconstruction.dense;

export fn relief_solve(
    width: usize,
    height: usize,
    image: [*]const f64,
    light: *const dense.Light,
    steps: usize,
    smoothing: f64,
    depth: [*]f64,
    normals: [*][3]f32,
    residual: [*]f32,
) [*:0]const u8 {
    const grid = dense.Grid{
        .domain = .{ .width = width, .height = height },
        .cam = .{ .pitch_x = 1, .pitch_y = 1 },
    };
    const n = grid.domain.validate() catch |err| return @errorName(err);
    const bytes = dense.workspaceBytes(n) catch |err| return @errorName(err);
    const alloc = std.heap.page_allocator;
    const memory = alloc.alignedAlloc(u8, .@"8", bytes) catch return "OutOfMemory";
    defer alloc.free(memory);
    var solver = dense.Solver.init(grid, memory) catch |err| return @errorName(err);
    const model = dense.Model{ .light = light.* };
    const report = solver.solve(.{ .model = model, .image = image[0..n] }, .{
        .outer = steps,
        .inner = 50,
        .eta = smoothing,
    }, null) catch |err| return @errorName(err);
    if (report.status == .numerical_failure or report.status == .no_information)
        return @tagName(report.status);

    @memcpy(depth[0..n], solver.heights());
    for (solver.residuals(), 0..) |e, i| {
        const normal = (grid.sample(model, solver.heights(), i) orelse return "MissingNormal").normal;
        // Camera axes are right, down, away. Encode right, up, toward.
        normals[i] = .{
            @floatCast(0.5 + 0.5 * normal.x),
            @floatCast(0.5 - 0.5 * normal.y),
            @floatCast(0.5 - 0.5 * normal.z),
        };
        residual[i] = @floatCast(@abs(e));
    }
    return @tagName(report.status);
}
