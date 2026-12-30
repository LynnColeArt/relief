# G38–G41 · Peak preservation across landscapes

The automatic curve improved tolerance to a deliberately shifted depth range. On the original ranges it traded gains on Fuji and the Matterhorn for losses on Three Sisters. The strongest visual improvement came from changing the mountain interior while keeping a sharp skyline. Keep both experiments out of production pending broader testing.

## G38 · Find the peaks and calibrate the curve

The [lab](../bench/peak_lab.py) assumes an open mountain view. Accumulate RGB gradient magnitude vertically at scales 1, 3 and 7, penalize texture above each candidate, and find a connected maximum-score path with up to five rows of travel per column. Either contrast polarity can win. This allows bright snow on blue sky. The path always makes a choice, even in clouds.

The new views use a relative depth hypothesis with a sky plateau, softened silhouette, common vertical slope and band-limited luminance detail. The original cornfield uses its saved G33 depth. Fit a piecewise linear map with endpoints 0 and 1. Send the sky 95th percentile to .015, median depth 4–17 rows below the ridge to .10 and bottom-fifth 95th percentile to .90. Reject missing or poorly separated bands. Input knots are automatic. Output values are design choices informed by [G35](depth-only.md). This estimates a conditioning curve, with no claim of metric depth.

The four new maps share a designed sky level of .15. Their middle anchors fell at .441–.459 and near anchors at .788–.795. This is a narrow test of range variation. For the deliberate stress test, replace depth z with .25 + .6z before applying either curve. Re-estimating the three anchors cancels this affine change between the outer anchors. On seed 1701 support rose from 82% fixed to 92% recalibrated across eight summit windows. The shifted fixed Matterhorn turned into spires. Recalibration restored its outline but retained angular foreground artifacts.

## G39 · Separate placement from identity

Approximate manual summit heights and tracked input heights at the same columns appear below, in pixels from the top. The other columns give generated edge support in percent across three paired seeds. Each row averages its own summits. The original cornfield served as a development check and has no isolated summit scoring.

| View | Manual / tracked | Fixed | Automatic | Smooth interior | Smooth spectral | Smooth with exclusions |
|---|---|---:|---:|---:|---:|---:|
| Tre Cime | 71/70, 47/53, 93/93 | 93 | 92 | 91 | 93 | 93 |
| Fuji | 80/80 | 75 | 89 | 79 | 60 | 74 |
| Matterhorn | 8/7 | 84 | 99 | 98 | 99 | 95 |
| Three Sisters | 134/134, 130/130, 116/117 | 81 | 64 | 82 | 83 | 91 |

[Score](../bench/peak_score.py) each summit over 73 columns centered on a manual x coordinate. Measure the fraction of estimated ridge points with a strong RGB edge within two pixels along each axis after Gaussian smoothing at σ 1.3. Repeat 32 rows lower to estimate texture interference. The first check with radius 4 and threshold .055 saturated at 99% even as interior support reached 86% for auto. After seeing this, tighten to radius 2 and threshold .12. These exploratory measurements include repeated seeds and depend on that threshold. A strong cloud edge or a tower can score well. [Per-peak readings](peaks/scores.csv) include both traces.

## G40 · Change the surface under the contour

Extending the vertical ramp independently down each column produced organ pipes and walls. Instead, compute the Euclidean distance inside the terrain mask, smooth it at σ 18 and add a mild cubic trend down the image. Blend this through the original silhouette softened at σ 1.3. This second geometry experiment replaces the calibrated ramp and drops the original texture term. It does not isolate the effects of those two changes.

Three Sisters lost the foreground lattice and kept three distinct peaks across the three monochrome seeds. The central Tre Cime notch still varied, and the tracker picked a snow edge on the far right. The Matterhorn sometimes acquired an implausibly smooth crease. The spectral Fuji at 23887 gained another mountain behind the expected one. Peak support cannot detect that duplication.

## G41 · Check vegetation and structures

Use the same prompt and noise for each pair. Add trees, forest, houses, buildings, rooftops and architecture to the negative prompt only for guard and clear. Spectral uses the earlier luma-preserving native palette. All 116 generations across 57 recorded jobs started from empty latents. The generator received depth controls and text only. The [G34 sampler settings](depth-only.md) apply with height rounded to a multiple of eight and width 512. Only the external generator uses neural models.

| Variant | Edge support | Interior support |
|---|---:|---:|
| Fixed | 85% | 28% |
| Automatic | 82% | 32% |
| Automatic with exclusions | 90% | 48% |
| Automatic spectral | 83% | 33% |
| Column slope | 85% | 34% |
| Smooth interior | 87% | 27% |
| Smooth spectral | 86% | 29% |
| Smooth with exclusions | 90% | 34% |

Each percentage weights the eight summits equally across seeds 1701, 6019 and 23887. Visual review found trees below Tre Cime in several early outputs and tree-covered hills in the original field at 6019. The Three Sisters source already has rooftops near the lower edge. Its generated lattice was more extensive. I saw no clear new buildings or tree lines across the 12 smooth monochrome outputs with exclusions. There are still ambiguous rock spires and snow seams. Fuji at 23887 gained a large background peak even with exclusions. The extra prompt cannot guarantee scene identity.

The curve was fixed before generating these views. The smoother controls and the stricter metric followed inspection. Next freeze them on separate locations, include forested and built scenes where removing features would be a failure, and annotate saddles, duplicate peaks and invented objects independently.

## Reproduce

Place the original Wikimedia Commons JPEGs in SRC under the short names below. The repository contains only code and measurements. Use the [G33 environment](skyline.md), built Relief bridge, and an isolated ComfyUI input directory pointing to RUN. The runner groups equivalent sampler branches together for replay. Omit the server switch for map export alone.

- [cime.jpg](https://commons.wikimedia.org/wiki/File:2019_Tre_Cime.jpg)
- [fuji.jpg](https://commons.wikimedia.org/wiki/File:View_of_Mount_Fuji_from_%C5%8Cwakudani_20211202.jpg)
- [horn.jpg](https://commons.wikimedia.org/wiki/File:Matterhorn_from_Domh%C3%BCtte_-_2.jpg)
- [sisters.jpg](https://commons.wikimedia.org/wiki/File:Three_Sisters_Rockey_Mountains_Canmore.jpg)

```sh
SRC=zig-out/g38/src
RUN=zig-out/g38/run
cp zig-out/g30/run/field-daygray.png "$SRC/field-original.png"
python bench/peak_lab.py "$SRC" "$RUN" --server http://127.0.0.1:8194
python bench/peak_score.py "$RUN" zig-out/g38/scores.csv
```
