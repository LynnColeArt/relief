# G62–G65 · Continuous mountain coordinates

**The most reliable gain was preserving Natural Image detail in the maps.** A continuous cross-slope coordinate helps span missing anchors in controlled terrain. It still inherits bad ridge and channel assignments in photographs. The generated images were weakly sensitive to the locations of fine textures. Keep these methods experimental.

## G62 · Curved sections

Solve a discrete Laplace equation with zero at drainage traces, one at crests and reflecting frame boundaries. Conflicting anchors are free. Without both classes the solution is neutral. The scalar u gives relative position across a slope. Apply the cubic 3u² − 2u³ for horizontal tangents at the two anchors. Follow the negative gradient with midpoint steps of .7 pixels for up to 100 steps, accepting channel arrivals within one pixel. Stop on unresolved paths. Directional variants multiply the horizontal gradient and horizontal graph conductance by the same factor.

Fit a second coordinate v on each flank by least squares against the rotated gradient of u. Omit edges touching either anchor and add a small diagonal term (1e−5) to fix the additive freedom. Use a positive local Jacobian above 1e−7 outside the one-pixel anchor neighborhood as evidence that the region has a usable orientation. This is a local check. Overlapping distant patches and disconnected branches need separate handling. In the photo solver, smooth this validity mask and weight the relief contribution by it. The outer envelope and local shading are estimated separately. No texture warping is needed to add detail at the original image pixels.

Median height RMSE on synthetic terrain, with heights scaled to [0,1]. Each row covers four rotations and three gap widths. Compare the [previous straight-section rule](flanks.md) with the isotropic field before bridging and the selected directional field after bridging. All fields use the same final screened smoother.

| Terrain | Straight | Isotropic, open gaps | Selected |
|---|---:|---:|---:|
| Winding crest | .109 | .040 | .050 |
| Curved valley and crest | .159 | .071 | .120 |
| Branching crest | .108 | .069 | .089 |

The isotropic method lost on intact traces pooled across scenes (.070 versus .060), but with a 28-pixel strip removed it scored .069 versus .173. The controls have analytic cosine flanks. We supply trace locations, rotate by 0°, 25°, 50° and 75°, and score only the interior. In the branching case a valley grows between diverging ridge arms. Local coordinate validity fell to a median 93.8% there, versus over 99% on single ridges. [Per-case results](coordinates/controls.csv)

## G63 · Missing boundaries

Pair mutually compatible endpoints by distance and outward tangent agreement. Reject candidates crossing occupied trace pixels. The main pipeline uses straight chords no longer than 24 pixels. An exploratory comparison extends reach to 44 pixels and adds cubic Hermite tangents with a more permissive angular gate.

Across the twelve 28-pixel gaps, the short rule could not bridge any. The long chord recovered 139 of 557 missing pixels within 1.5 pixels of a new trace, with 20 of 151 added pixels off target. The curved variant recovered 145 but misplaced 62 of 214. Median height RMSE was .069 unbridged, .066 with long chords and .067 with curves. The score in [gap diagnostics](coordinates/gaps.csv) counts only newly placed pixels. The earlier controls CSV counts support from the entire remaining trace, including gap edges.

On the 12 fresh photographs, short bridging changed median crest F1 from .386 to .388. The detector still misses many boundaries.

## G64 · Competing assignments

Hold back every fifth 13-pixel block in a staggered pattern. Score horizontal conductance ratios 1, .25 and 4 on withheld crest and stream values, weighting the two classes equally. Refit the winner using all traces. This is a consistency test on extracted anchors, which can share image errors. It chose 4 on 11 of 12 fresh tiles. That choice did poorly on curved synthetic terrain. It can also be biased by the southward derivative used to detect crests.

Use the [paired flank probes](flanks.md) from the previous lab. Median paired accuracy on fresh tiles was 2.3% nearest, 1.6% isotropic and 1.5% selected. Requiring all three paths to land within three pixels of the isotropic endpoint raised conditional accuracy to 3.7% at only 29.8% pair coverage. With reference traces, isotropic paths reached both targets in 30.3% of pairs. Those reference paths use privileged information. [Paths](coordinates/paths.csv) · [Selection](coordinates/selection.csv)

## G65 · Broad shape and fine relief

The aerial solver adds .4 times the standardized chart contribution to the [G53 shading estimate](basins.md). Compare this with adding another .25 times native Natural Image height minus a Gaussian blur of σ=2.5 pixels. Natural uses the native automatic lighting mode, sRGB input, convexity .65 and radius 16. Larger scores mean better correspondence. See [cross-section metrics](watersheds.md) for flank imbalance and tilt-free curvature.

| 12 fresh aerial tiles | Elevation rank | Flank imbalance | Tilt-free curvature |
|---|---:|---:|---:|
| Shading | .176 | .121 | .352 |
| Shading + coordinates | .269 | .147 | .339 |
| Shading + coordinates + detail | .269 | .147 | .339 |

Broad rank did not transfer consistently. On the 12 repeat tiles it fell from .237 for shading to .176 with coordinates. Tilt-free curvature there went from .401 to .356 and .348 after detail. A broad gain on one split does not establish accurate volume. These are relative terrain elevations, not absolute volume or camera distance. [Geometry](coordinates/geometry.csv)

### Five oblique images

Hold the G61 skyline, foreground limits, prompts and seeds fixed. Apply the .038-scaled chart correction over the original axis envelope. Fade from zero three pixels inside the boundaries to full correction at 15 pixels. Compare two ways to add the same native fine signal to the oblique controls.

- Direct addition uses .022 times tanh of the fine signal.
- Separated scales use a support-normalized σ=6 blur of the quantized chart correction and .022 times the fine signal clipped to ±2.

The spectral palette preserves monochrome luma before quantization. Score decoded luma more than five pixels inside the mountain. Native correlation compares its σ=2.5 high-pass directly with the native high-pass. Broad correlation compares σ=8 blurred corrections relative to the baseline with the chart-only correction. These scores evaluate fidelity to the two component signals, not their physical correctness.

| Median across five images | Native mono | Native spectral | Broad mono | Broad spectral |
|---|---:|---:|---:|---:|
| Direct | .746 | .744 | 1.000 | 1.000 |
| Separated | .848 | .846 | .997 | .997 |

The original cornfield remains difficult (.234 to .361 mono). Only 235 pixels reach the fully weighted core there. Fuji improved from .559 to .767. The [matched factorial check](coordinates/factorial.csv) uses quantized starting components in all four arms. With tanh, blurring raised the median from .740 to .759. With clipping, it raised .833 to .844. Most improvement came from compressing native amplitudes less. The extra detail can include pigment or shadow errors.

[Band measurements](coordinates/bands.csv) include native, broad and broad_gain. The corr and gain columns there and in [the initial detail comparison](coordinates/detail.csv) use a second high-pass on the target fine signal to measure response in the output band.

### Fixed-seed generation

120 new ComfyUI generations and 30 G61 baseline outputs. All five scenes used seeds 1701, 6019 and 23887. SD 1.5, depth ControlNet strength 1, 20 Euler steps, CFG 7 and empty latent noise. The source photograph never enters generation. The map-only audit found exactly one level of uniform darkening in all 20 monochrome echoes, matching G61. All 20 spectral echoes matched exactly. Relief itself remains non-neural.

| Mean of available scene-seed scores | Skyline | 32 px below | Peaks | Saddles | Source texture |
|---|---:|---:|---:|---:|---:|
| Mono direct | .841 | .295 | .925 | .912 | .092 |
| Mono separated | .822 | .283 | .890 | .891 | .099 |
| Spectral direct | .850 | .338 | .813 | .894 | .190 |
| Spectral separated | .860 | .346 | .865 | .939 | .224 |

The first four columns are edge support. Unrelated edges can count. Source texture is spatial correlation of local RMS high-frequency luma between photograph and output (σ=4 window on σ=2.5 high-pass). Signed pixel correspondence between native fine relief and generated high-frequency luma averaged within ±.01 across methods. Relighting changes signs, so this is a strict diagnostic. At seed 6019 the field became rolling hills and the Matterhorn acquired repeated snow terraces. Improved map fidelity does not ensure that diffusion retains individual markings.

[First 90 runs](coordinates/transfer.csv) · [Additional 30](coordinates/split.csv) · [All texture scores](coordinates/generated.csv)

The next useful test would separate true small relief from markings using paired synthetic renders with the same geometry under different materials, then measure detail survival at the spatial resolution actually consumed by the generator.

## Replay

Use the [G58 environment, saved envelopes and source images](flanks.md) and the same [tile providers](basins.md). The two splits use 12 fresh k/l offsets and 12 previous i/j offsets within the same six areas. [Positions and hashes](coordinates/inputs.csv) identify these [USGS images](https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer) and [Mapzen elevations](https://registry.opendata.aws/terrain-tiles/) with [terrain credits](https://github.com/tilezen/joerd/blob/master/docs/attribution.md). The reference can differ in registration or capture date.

Point the isolated ComfyUI server input at zig-out/g62/run for both steps. Omit the server flags for maps only. Generation scores and the viewer require the generated files and G61 baselines.

```sh
D=zig-out/g62
mkdir -p "$D/stats" "$D/run"
zig build comfy -Doptimize=ReleaseFast
python bench/basin_data.py "$D/data" --coordinates
python bench/chart_controls.py "$D/stats/controls.csv"
python bench/chart_gaps.py "$D/stats/gaps.csv"
python bench/chart_score.py zig-out
python bench/chart_paths.py zig-out
python bench/chart_photos.py zig-out --server http://127.0.0.1:8194
python bench/chart_bands.py zig-out --server http://127.0.0.1:8194
python bench/chart_retention.py zig-out
python bench/chart_view.py zig-out
python -m unittest discover -s bench
```
