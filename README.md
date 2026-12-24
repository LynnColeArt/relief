# relief

A research project for a training-free Zig library that estimates visible surface
depth and normals from one photograph. The first target is shallow relief on
diffuse surfaces. This repository contains a mathematical specification and
an executable experiment. There is no reconstruction API yet.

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
