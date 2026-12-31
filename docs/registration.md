# G78–G81 · Which library edges survived?

**We can suppress almost all competing edges, but we give up the shelf detail we wanted.** The old transfer can also weaken an edge until it no longer registers at its original location. Counting only duplicates rewards that failure. The clean-edge rate below requires both a surviving original edge and no competing peak.

The [series](registration/series.csv) covers four photos, monochrome and spectral depth, and two generated 512 anchors per encoding. Each pair of anchors (seeds 23887 and 1701) shares one independent 1024 donor (seed 23887) from G70. We evaluate 13 variants per case including the enlarged anchor. These are 208 postprocessing results using prior generations. No diffusion model was run or added. The filters have no access to source photography. The original is a scoring reference. G81 additionally uses Relief depth.

## G78 · Can the registrar find the right surface?

We estimate dense forward and backward motion with OpenCV DIS on locally normalized brightness plus unsigned contour strength. Flow at an anchor pixel points into the donor. This is an approximation to correspondence. Independently generated rooms need not contain the same surfaces.

[32 synthetic controls](registration/controls.csv) combine two random texture seeds, four horizontal shifts, a vertical sinusoidal deformation proportional to the shift, unique or tiled texture behind 32 px bay spacing, and an optional new obstruction. For visible interior pixels, an inlier has endpoint error under 2 px. We also initialize the flow from the strongest global match of a central template and record an alternative at least six pixels away on either axis.

| Horizontal shift | Unique, local | Unique, initialized | Repeated, local | Repeated, initialized |
|---|---:|---:|---:|---:|
| 0 px | 99.1% | 99.2% | 99.1% | 22.4% |
| 4 px | 99.1% | 99.3% | 99.1% | 11.5% |
| 10 px | 99.2% | 99.3% | 99.3% | 11.4% |
| 20 px | 0% | 99.4% | 0% | 24.4% |

At 20 px the local solution jumps by roughly a bay. In repeated scenes the mean score gap between the top two global hypotheses is only .0005, versus .0707 for unique texture. Even a forward and backward round trip can close on the wrong shelf. The [four library comparisons](registration/peaks.csv) have weak best global scores (.061–.086). We keep the global hypothesis diagnostic separate from the local-flow photo trials.

## G79 · Measure detail transport without rewarding erasure

Sample the anchor across isolated high-gradient contours, averaging five nearby parallel profiles along each tangent. We select peaks at σ 1.4, thin in raster order, and require the smoothed profile gradient to exceed .035, with no secondary peak above 45% of its height at offsets of 5–14 px. At those same locations in each result, a main edge survives when a same-sign gradient within ±2 px reaches 55% of the original. A competing peak of either sign must meet that same threshold 5–14 px away.

* **Lost** includes displaced, weakened and reversed edges.
* **Doubled** requires a surviving main edge and a competing peak.
* **Clean** requires a surviving main edge without a competing peak.

These are proxy measurements, not labels for physical duplicates. Real nearby features can count as competing peaks. We average the four library cases equally across 9,538 sampled positions. Adjacent readings often describe the same contour. Fine F1 compares oriented edges against the photograph at 1024. Shelf F1 uses two exposed side strips, x below 86 or above 938 and y between 210 and 618. Correlation measures signed brightness correspondence at 8–16 px. A high F1 can coexist with poor signed registration.

| Library method | Clean | Doubled | Lost | Fine F1 | Shelf F1 | Correlation |
|---|---:|---:|---:|---:|---:|---:|
| Enlarged anchor | 99.8% | 0.2% | 0.0% | .239 | .237 | .001 |
| Original transfer | 19.2% | 6.4% | 74.4% | .393 | .416 | .122 |
| Warp then filter | 44.8% | 10.2% | 44.9% | .306 | .315 | −.001 |
| Transport filtered detail | 44.6% | 9.3% | 46.1% | .309 | .309 | −.002 |
| Local warp | 45.4% | 7.7% | 46.9% | .309 | .303 | .020 |
| Directional filter | 84.8% | 12.2% | 3.0% | .299 | .290 | .044 |
| Narrow protection | 87.6% | 10.5% | 1.8% | .291 | .299 | .059 |
| Narrow with matches | 86.6% | 10.7% | 2.7% | .295 | .303 | .060 |
| Confidence gating | 97.1% | 2.6% | 0.3% | .240 | .237 | .016 |
| Wide protection | 99.1% | 0.8% | 0.04% | .237 | .233 | .017 |

The original transfer replaces high-pass luma at σ 3. Warping the donor first and warping its high-pass signal instead give similar losses. The local warp restricts motion to boundary neighborhoods. Directional filtering subtracts residuals coherent along local tangents. Narrow protection keeps the original edge core and adds a weaker σ 1.2 donor band there. The matched version admits transported detail according to confidence. The narrow rule has higher clean survival than the old transfer but also **more** measured doubles. It cannot be called a solution.

[Threshold checks](registration/library.csv) vary the survival and duplicate threshold together from 45% to 65%. Wide protection retains 97.9–99.4% clean profiles and narrow protection 79.5–91.0%, versus 10.1–36.3% for the original transfer. The parallel column counts a secondary peak even when the primary disappears. The aggregate ranking is more informative than any one rate. The monochrome library pilot informed the filtering variants. These results are exploratory.

## G80 · Can we tell when to abstain?

Confidence combines forward/backward closure, local descriptor correlation, valid bounds and deformation area. At 20 px with repeated texture, the gate accepts 65.4% of visible pixels while none of those accepted matches fall within 2 px. It also accepts 47.6% of the hidden region. The coverage threshold is 0.5 in the controls. The image filter uses soft weights.

On the library the wide mask keeps 99.1% clean, but the reflected mask still keeps 90.6% and constant attenuation keeps 94.7%. Much of the effect comes from reducing transfer strength. Outside the library, wide protection improves clean survival from 40.9% to 96.8% while 8–16 px correlation drops from .192 to .051. These tests favor retaining alternative matches and asking for independent evidence before transporting across a repeated structure.

## G81 · When should depth correct composition?

The [skyline experiment](registration/sky.csv) tracks a connected sky-to-ground transition from the generated image and warps vertically toward the strongest connected rise in the G66 depth prior. Movement tapers away from the skyline. A control shifts the correction horizontally by half a frame. Errors use eleven pre-existing source landmarks on the 512 grid. Neither the landmarks nor source pixels guide the warp.

| Mean absolute error | Before | Depth correction | Shifted correction |
|---|---:|---:|---:|
| Anchor | 2.93 px | 3.07 px | 3.34 px |
| With subsequent detail transfer | 4.16 px | 4.34 px | 4.59 px |

The depth target itself misses the landmarks by 3.00 px. On [deliberate ±20 px disturbances](registration/shift.csv), the same repair reduces mean error against the photo from 20.18 to 3.15 px and against the original generated trace from 20.15 to 1.73 px. All tested vertical mappings remain monotone. Gross displacement is recoverable here. A trace already within the target's error range offers little reason to move it. Realigning a hill cannot recreate a missing mountain.

## Reproduce

Use the original G66 inputs including field-base, G70 independent hiuniform donors, G74 anchors, and the existing native bench environment with OpenCV DIS. From the repository root run

```sh
zig build comfy -Doptimize=ReleaseFast
python bench/registration_series.py zig-out --workers 4
python bench/registration_controls.py zig-out
python bench/registration_library.py zig-out
python bench/registration_repair.py zig-out
python bench/registration_diagnostics.py zig-out
python bench/registration_view.py zig-out
python -m unittest discover -s bench
```

Open `zig-out/g78/index.html`. Choose an anchor seed, encoding and method. Enable library profile marks and drag across the row to compare detected losses and doubles. The landscape panel uses the same encoding and seed.
