# relief

Relief is a Zig library for visualizing depth and a research project in
training-free surface reconstruction. The current API colorizes an existing
depth field. Single-image reconstruction is still experimental.

![A sunset sailboat, its Inlet depth map and grayscale depth map](docs/sailboat.png)

The example generates a lake scene and its depth together. The sun and
reflections change the illustration without adding bumps to the water.
The mast, sails and rigging have their own depth. Inlet maps near to red
and far to blue. Grayscale runs from black to white.

## Run the preview

With Zig 0.16.0 in the repository root, run

```sh
zig build test
zig build preview
```

Open `zig-out/lake.ppm`, `inlet.ppm`, `grayscale.ppm` and `legend.ppm`
in a PPM viewer. The example prints five legend ticks, checks both palette
passes against an untouched copy of the depth buffer and verifies a partial
redraw against a full render. See [the example](examples/preview.zig).

## Colorize a depth plane

Import the package module `relief`. For a contiguous 2 × 2 input, the entire
render path can use caller storage.

```zig
const color = @import("relief").color;

pub fn example() ![4]color.Pixel {
    const palette = color.Palette.init(.inlet);
    var pixels: [4]color.Pixel = undefined;
    try color.renderInto(
        .{ .data = &.{ 0, 0.25, 0.5, 1 }, .width = 2, .height = 2, .stride = 2 },
        null,
        .{ .data = &pixels, .width = 2, .height = 2, .stride = 2 },
        .{ .near = 0, .far = 1 },
        &palette,
    );
    return pixels;
}
```

The [renderer](src/color.zig) writes straight-alpha sRGB RGBA8. Pass an
optional byte mask as the second argument. Zero mask entries and nonfinite
depths become transparent black unless `.invalid` is set on the mapping.
Use finite, increasing bounds in depth units and set `.reverse = true` to
reverse the palette. Compare frames using the same bounds.

Strides count elements. Source and destination memory must be disjoint.
Reuse the palette and mapping across calls. For a dirty rectangle, pass
matching `.subview(rect)` results for depth, target and any mask.

## Reconstruction research

**How much detail survives in one image?** A shallow ridge can leave measurable
contrast even when its height is a fraction of a pixel pitch. Rotate the light
and the same ridge can become indistinguishable from a groove. Allow arbitrary
paint and a flat sheet can reproduce both images individually. Resolution alone
cannot answer the question.

- [Evidence and literature](docs/evidence.md) examines what published results establish.
- [Mathematical specification](docs/specification.md) defines the inverse problem, gauges, solver and outputs.
- [Experiment and evaluation protocol](docs/evaluation.md) quantifies a controlled case and defines tests for real recovery.
- [False-color implementation plan](docs/colorization-plan.md) covers the Zig API, palette design, interactive updates and verification.

## Reproduce the first experiment

With Zig 0.16.0, from the repository root run

```sh
zig test experiments/corrugation.zig
```

The test renders a periodic profile with exact diffuse shading, filters it,
then estimates signed amplitude with a linear inverse. It checks two distinct
ambiguities and reports the predicted standard deviation under independent
sensor noise. No assets, weights or third-party packages are required.

For a period of eight samples and true amplitude 0.05 in pixel-pitch units,
the favorable case gives an expected estimate of 0.049971 and a noise standard
deviation of 0.001820. This is a known-pattern measurement over 256 samples.
It establishes neither subpixel lateral resolution nor accuracy on photographs.

## Fit once and reuse

```zig
const fitted = try color.fit(depth, mask, .{ .percentile = .{ .low = 0.01, .high = 0.99 } });
try color.renderInto(depth, mask, target, fitted.mapping, &palette);
const clipped = try fitted.clipping(depth, mask);
```

Choose `.min_max`, `.{ .fixed = .{ .near = 0, .far = 1 } }` or percentiles.
Automatic fitting ignores masked and nonfinite values, returns `NoValidSamples`
when none remain and records valid count and extrema in `stats`. Fixed ranges
skip the scan. A constant field maps to the midpoint. Collapsed percentile
bounds on a varying field fall back to the full range and set `fell_back`.

Percentiles use zero-based rank floor(p × (count − 1)). After the statistics
pass, four radix passes select both ranks with two 256-entry counters
(4 KiB total on 64-bit targets). The input stays in place. Reuse the mapping
for dirty regions and fitting comparisons. Request clipping counts separately.
