const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const relief = b.addModule("relief", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    const test_step = b.step("test", "Test the library and corrugation experiment");
    const experiment = b.createModule(.{
        .root_source_file = b.path("experiments/corrugation.zig"),
        .target = target,
        .optimize = optimize,
    });
    for ([_]*std.Build.Module{ relief, experiment }) |mod| {
        const tests = b.addTest(.{ .root_module = mod });
        test_step.dependOn(&b.addRunArtifact(tests).step);
    }
}
