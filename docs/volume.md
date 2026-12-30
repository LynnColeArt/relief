# G42–G45 · Mountain continuity

**Keep a sharp silhouette and estimate the interior independently.** Directional smoothing gave the best compromise between overall shape and saddle relief on the rounded controls. Very broad smoothing erased the valleys. Some photographs still produced a central crease even with a smooth depth input.

These are non-neural Relief experiments. External ComfyUI evaluation used 150 new generations in 93 jobs. Three seeds (1701, 6019, 23887), prompts, model and sampling settings follow [G38–41](peaks.md). All runs start from noise. Only control maps enter the generator as images. We reused 12 previous baseline outputs with byte-identical controls and six earlier Fuji comparisons. Production defaults are unchanged.

## G42 · Recovering volume

[Four alternatives](../bench/volume_lab.py) to the previous smoothed distance transform (mass) use the same connected outline. Each separately composites the silhouette with a 1.3 px blur. No change in estimated summit location is required to change interior relief.

* Broad integrates a blurred land mask vertically, using a Gaussian with standard deviation 17% of image height.
* Flow adds 35% weight at 5.5% height to recover shorter features.
* Round starts from the square root of vertical drop below the skyline. It blends a local front with broader support as depth increases.
* Axis smooths a power-law front (exponent .58) more vertically than horizontally. Gaussian widths are 7.5% of image height horizontally and 18% vertically. The axes are fixed in image coordinates. This does not estimate local geological dip.

[Analytic controls](../bench/volume_shape.py) use a sum of three unequal hills. Render the same skyline with linear, parabolic and laterally asymmetric front sections. Seed 42 was used to explore five smoothing pairs. We chose the directional compromise before generating 12 more profiles with seed 7243. The table gives medians on those 12 new **parabolic** surfaces. It does not measure cubic meters or the backs of mountains.

| Control | Normalized shape error | Upper volume error | Saddle contrast recovered | Curvature error × 1000 |
|---|---:|---:|---:|---:|
| Previous | .475 | 40.6% | 17.6% | 3.57 |
| Broad | .486 | 28.1% | 5.9% | 3.68 |
| Flow | .417 | 27.9% | 18.0% | 3.59 |
| Round | .421 | **10.2%** | 28.3% | **2.25** |
| Axis | **.214** | 13.9% | **54.3%** | 3.20 |

For shape, fit scale and offset to truth inside the silhouette, excluding a 14 px boundary. Divide RMS residual by the standard deviation of true depth. Curvature error uses the 99th percentile of the residual Hessian magnitude after 2 px smoothing, divided by the reference spread away from frame edges. It measures bending error, not perceived creases in generated snow. For volume, use a separate calibration. Subtract a common .10 far plane, match the integrated depth of the bottom fifth to truth by one gain, then compare integrated depth over the remaining interior. Absolute relative error depends on the chosen plane. For saddles compare fitted mean peak depth minus saddle depth at the same row, 24 px below each saddle, to the corresponding true contrast.

[All 180 measurements](volume/synthetic.csv) show why no single ranking suffices. On linear sections Flow had 2.2% upper volume error against 18.6% for Axis. On asymmetric fronts Axis shape error rose to .687 despite identical contours. These maps cannot identify hidden asymmetry from the skyline alone.

## G43 · Peaks and saddles

[Map readings](volume/surface.csv) and [generated contours](volume/points.csv) answer different questions. The seven usable photo traces contain 17 peak candidates at least 36 px apart with 14 px prominence and 10 intervening saddles. We measure support within 16 columns on each side using the [G38 edge test](peaks.md), plus a displaced check 32 rows lower. The trace is inferred. Peaks are weighted equally, so views with many summits count more. A tree line can earn a high score.

| Generated control | Peak support | Saddle support | Displaced peak / saddle |
|---|---:|---:|---:|
| Previous | 88.5% | 94.8% | 16% / 17% |
| Flow | 90.1% | 94.7% | 16% / 22% |
| Round | 90.1% | 92.8% | 17% / 20% |
| Axis | 91.7% | 95.2% | 23% / 21% |
| Flow spectral | 83.0% | 87.4% | 21% / 24% |
| Axis spectral | 84.1% | 87.9% | 24% / 28% |

The displaced response increased too. Treat small differences cautiously. Round retained more summit edge support than Axis on Fuji (.90 versus .66) and the Matterhorn (1.00 versus .78). Three Sisters kept separate peaks but seed 23887 still turned rock into smooth folds. On the photo maps Axis had a higher median normalized interior curvature than the previous control (.000530 versus .000413), and Round was higher still (.00149). Reducing raw curvature indiscriminately suppresses real relief. A visible vertical seam remains in several Matterhorn generations.

## G44 · Duplicate geometry

At Fuji seed 23887, Flow monochrome rendered a single summit. Flow spectral added another mountain. [Exchanging chroma](../bench/volume_echo.py) on either side of the same silhouette produced suspicious extra terrain with sky color alone and a second flank with land color alone. Stronger monochrome control (1.4) kept a single peak at that seed but introduced banding at 1701.

The [review flag](../bench/volume_score.py) finds a straight edge at least 70 px long more than 18 px above the intended ridge. It flagged seven of [34 Fuji outputs](volume/fuji.csv), all at 23887, including earlier problem cases and apparent false positives on stronger monochrome and Axis. The threshold was selected after inspection. Clouds, extra slopes and straight edges are ambiguous. Do not use this to certify or automatically reject an image.

## G45 · Unfamiliar landscapes

The first broad and Flow trials used frozen geometry. Round, Axis and the following probes are exploratory follow-ups. Watzmann preserved its two main peaks. Grindelwald often lost the village. Banff has no visible sky and produced architectural distortions. We retained its initial failed controls, skipped later variants, and excluded traces with median height above the first tenth of the frame from scoring. That screening rule was added after seeing Banff.

At Moraine Lake seed 1701, trees took over the mountain silhouette. [Separate layers](../bench/volume_lake.py) estimate the forest from green dominance and shore from the strongest fall in its row coverage. The inferred shore was row 242 against a hand estimate of 245. Both automatic and hand-marked controls brought back the mountains at that seed. Seed 6019 still introduced a second blue band. Forest and water need separate ownership evidence, and this color heuristic is specific to the example.

## Reproduce

Use the [G38 environment and four originals](peaks.md). Add these full-resolution Commons images to SRC with the indicated local filenames. Keep all photographs outside the isolated ComfyUI input directory RUN.

* [lake.jpg](https://commons.wikimedia.org/wiki/File:Moraine_Lake_17092005.jpg)
* [watz.jpg](https://commons.wikimedia.org/wiki/File:Watzmann_von_Norden.jpg)
* [banff.jpg](https://commons.wikimedia.org/wiki/File:Town_of_Banff_viewed_from_Sulphur_Mountain.jpg)
* [village.jpg](https://commons.wikimedia.org/wiki/File:Grindelwald_View_02.jpg)

The runner bundles equivalent branches from the exploratory runs. Omit server options for offline map and synthetic checks. The final command needs ComfyUI execution records and G38 outputs.

```sh
SRC=zig-out/g42/src
RUN=zig-out/g42/run
OUT=zig-out/g42/held
SERVER=http://127.0.0.1:8194
python bench/volume_lab.py "$SRC" "$RUN" --server "$SERVER"
python bench/volume_lake.py "$SRC" "$RUN" --server "$SERVER"
python bench/volume_echo.py "$RUN" --server "$SERVER"
python bench/volume_shape.py "$RUN" "$OUT"
python bench/volume_score.py "$RUN" zig-out/g38/run "$OUT"
```

Next test internal ridge and drainage directions against known terrain, including views with identical skylines. Require evidence of a sky boundary before using these controls on a valley or town.
