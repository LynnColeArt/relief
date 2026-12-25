# Relief 0.1.0

This first source release includes the Zig depth visualization library
and six recoverability atlases for single-image surface reconstruction.
It targets Zig 0.16.0 and requires no external Zig dependencies.

## MIT license

Relief 0.1.0 is licensed under the [MIT License](https://github.com/LynnColeArt/relief/releases/download/v0.1.0/LICENSE). Vendored palette data retains its [third-party licenses and notices](https://github.com/LynnColeArt/relief/blob/v0.1.0/src/color/data/README.md).

Use **relief-0.1.0-mit.tar.gz** or **relief-0.1.0-mit.zip** for the source with the license included. These archives add the license, its Zig package entry and documentation. The implementation is identical to the original tag. The original archives and GitHub-generated tag downloads predate the license file. If you already downloaded one, keep the attached LICENSE with it.

Verify the two MIT archives and LICENSE with `sha256sum -c SHA256SUMS-MIT`. The original SHA256SUMS covers the original archives and both HTML reports.

## Public API

- Render an existing depth plane to caller-owned RGBA storage with
  `@import("relief").color`.
- Choose from nine built-in palettes or define custom color stops.
  Adjust the depth transfer independently of the palette.
- Use masks, strided views and partial redraws. Generate the sailboat
  example with `zig build preview`.

## Research tools

The synthetic suite and recoverability atlases cover periodic waves,
nonlinear harmonic cancellation, joint fitting, overlapping frequencies,
Fisher information, image-only confidence and competing hypotheses.
The two standalone Atlas VI HTML files open offline in a browser.

At a 90% confidence cutoff, competing hypotheses reduced accepted errors
from 9,653 to 4,366 across 1,652,400 synthetic tiles. Of the original
errors, 3,192 became accepted hits and 2,095 were withheld. All gains
came from the three-cycle target. The sweeps reused Atlas V conditions
and share draws across cells.

This benchmark scores the tallest periodic wave under a calibrated
camera and lighting model. The public library expects an existing depth
field. General depth and normal estimation from photographs remains
research work.

## Verify and run

After checking the appropriate checksums, unpack one source archive.
From the extracted directory, run

```sh
zig build test
zig build test -Doptimize=ReleaseSafe
zig build preview
zig build confidence -Doptimize=ReleaseFast -- --seed 46 --compete
```

The last command runs the full Atlas VI experiment and prints the
report path. Use seed 47 for the second sweep. See the README for
module integration and the other experiments. The palette data and
third-party notices are included under `src/color/data/`.
