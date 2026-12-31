# G54–G57 · Asymmetric mountain flanks

**Two independent trace detectors help distinguish flank shapes locally. Broad height ordering still favors shading plus drainage alone.** Keep both as experiments. The remaining polarity failures can invert whole landforms.

We ran the four experiments on 24 additional north-up aerial tiles, four per [previous study area](basins.md). Each estimate uses one RGB tile. Neither trace detector consumes heights, the other trace, its mask or the reconstructed surface. They share image formation errors and can fail together. Separate elevation tiles enter scoring and explicitly labeled reference controls. No fitted model, neural inference or generation was used.

## G56 · Watershed duality

Measure distance to the nearest ridge r and drainage trace d, each capped at 24 pixels. Smooth (d − r)/(d + r + 2) at σ=3 and standardize. This lets a narrow steep flank and a wide gentle flank occupy different spans. There is no assumed symmetry. It also assumes nearby traces belong together, which can fail across a divide. Single-trace controls use smoothed −r or d. The shading baseline is the G53 chromaticity correction with global light estimation. Add each standardized trace field to shading at gain 0.4.

| Source | Elevation rank | Local relief | Flank imbalance | Flank curvature | Two-sided crests |
|---|---:|---:|---:|---:|---:|
| Ridge traces | .043 | .158 | .010 | .197 | 41.7% |
| Drainage traces | .266 | .093 | .147 | .119 | 30.8% |
| Paired traces | .196 | .303 | .185 | .275 | 45.9% |
| Shading | .412 | .445 | .165 | .357 | 42.9% |
| Shading + ridges | .339 | .391 | .143 | .346 | 43.9% |
| Shading + drainage | **.473** | .426 | **.251** | .326 | 47.0% |
| Shading + paired traces | .405 | .432 | .216 | **.376** | 50.3% |
| Exploratory frequency split | .440 | .390 | .226 | .340 | **50.8%** |

All entries are medians of tile scores. Absolute volume is unobservable here. Elevation rank is Spearman correlation. Local relief uses correlation after removing σ=15 trends, with a 12-pixel margin for both. The remaining measures use cross-sections selected only during scoring.

1. Define reference crests by routing D8 on inverted terrain, with the [G52](basins.md) 80-cell threshold and σ=2 terrain smoothing. This captures more local spurs than terminal catchment boundaries. Use the most negative curvature axis from the Hessian of a further σ=4 smoothed reference. Orient consistently toward increasing column.
2. At each crest more than 21 pixels from an edge, sample both flanks at offsets 1 through 20 pixels by bilinear interpolation. Compute each side's mean drop from the crest. Keep locations with positive mean drop on both reference sides. The median tile has 1,606.5 probes. Nearby probes overlap. The unit of replication is a tile.
3. Correlate predicted and reference right-minus-left mean drops (`odd`). This is the signed cross-sectional area imbalance divided by width. For `bow`, first subtract the linear chord joining the crest and endpoint on each side. This removes any planar tilt and measures the difference in accumulated curvature effects. Two-sided crest retention (`convex`) requires a positive mean drop on both predicted sides at the reference position. It does not penalize extra crests elsewhere.

Pairing beats drainage alone on tilt-free curvature in 21/24 tiles. Rolling ridge traces by 75 pixels reduces median paired curvature correlation to .066. Rolling drainage instead gives .150. Adding the pair to shading improves curvature on 15/24 and crest retention on 18/24, but improves broad rank on only 9/24. San Juan G (.746 curvature correlation) and Panamint G (−.189) illustrate the spread. Even the combined shading estimate gets the larger-drop side right only 57.5% of the time.

Supplying reference ridge and stream positions raises paired curvature correlation to .642, versus .597 and .522 individually. Replacing ridges with boundaries between terminal catchments yields .596. Reference pairing reaches .962 two-sided retention by construction at many probes, yet imbalance correlation is only .198. **The positions constrain the shape more strongly than the difference in drop.**

After viewing the scores we added paired detail minus its σ=12 blur at gain 0.4 to shading plus drainage. Its broad rank recovers some of the loss, but the split trails the simpler methods on local relief. The split is exploratory and reuses the same sites.

## G54 · Image-space discovery

Extract dark lines with morphological closing (17-pixel disk) minus smoothed grayscale. Independently sum scale-normalized southward derivatives of corrected log intensity at σ=2,4,7 for shadow-to-light transitions. Take responses above the 75th percentile, discard components under 35 pixels and thin to centerlines. Collapse adjacent branch pixels and require exactly three connected exits at radius eight. These are candidate gullies and ridges, including possible markings.

| Median F1 | Ridge | Terminal divide | Drainage | Y junction |
|---|---:|---:|---:|---:|
| Direct traces | .354 | .293 | .357 | .078 |
| Shifted 75 pixels east with wrap | .254 | .188 | .285 | .055 |

Line masks allow three pixels, junctions use one-to-one matching within five. The small improvement for forks limits their use as constraints.

## G55 · Which way is downstream?

For each Y, pick the arm most opposed to the other two, the widest arm at the exit, or the largest sum of angular score and width relative to mean width. Score against the lowest reference exit. No supplied height enters the choice.

| Vote | Lowest exit among 798 | Within five pixels of a reference fork (206) |
|---|---:|---:|
| Angle | 312 (39.1%) | 104 (50.5%) |
| Width | 267 (33.5%) | 76 (36.9%) |
| Combined | 286 (35.8%) | 93 (45.1%) |

Uniform selection gives one third in expectation. The nearby subset is a diagnostic with possible repeated matches. Only 382 of 798 angle choices actually end below the center. A lowest exit can still be uphill.

## G57 · Competing terrain hypotheses

Remove the ten-pixel disks around Y candidates from both trace masks before interpolation. The underlying shading and detector context still see the photograph. Test unchanged shading plus masked traces and eight added planes at 45° intervals with standard deviation .65. Favor lower exits where the joint vote is stronger by normalized agreement of within-fork centered scores and negative heights. This withholds trace neighborhoods from the interpolator, not independent observations.

Selection lowers median rank from .403 to .301. Only seven tiles improve. Choosing by reference rank instead could reach .675, demonstrating candidate coverage. The selector cannot reliably supply the missing tilt. Adding a plane leaves the chord-subtracted score invariant.

## Lighting stress test

Render the same reference terrain with south and north lights. For the paired traces alone, reversing light drops ridge F1 from .572 to .031 and curvature correlation from .410 to −.348. Adding a blurred dark marking along known streams under southern lighting raises curvature correlation to .503. Shifting those markings by 75 pixels gives .360. These scalar hillshades isolate trace behavior and omit the RGB correction. The next test should estimate or abstain on local light polarity before imposing crest constraints.

## Replay

[USDA/USGS imagery](https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer) and [Mapzen elevation](https://registry.opendata.aws/terrain-tiles/) use the same zoom 13 grid. See [terrain credits](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) and [coordinates and SHA256 hashes](watersheds/inputs.csv). Potential flow and inverse flow are terrain proxies. The study does not establish oblique camera depth, actual water flow, new-region generalization or diffusion fidelity.

Use the [G50 bench environment](basins.md). Viewer exports use white for high terrain and the native spectral palette, with independent standardization per tile and clipping at approximately ±2.7 standard deviations. All scores use float fields before display conversion.

```sh
D=zig-out/g54
python bench/basin_data.py "$D" --dual
python bench/dual_lab.py "$D" "$D/final"
python bench/dual_controls.py "$D" "$D/final"
python bench/dual_scale.py "$D" "$D/final"
python -m unittest discover -s bench
zig build comfy -Doptimize=ReleaseFast
python bench/dual_view.py "$D"
```

[Traces](watersheds/discovery.csv) · [Votes](watersheds/flows.csv) · [Geometry](watersheds/geometry.csv) · [Candidates](watersheds/choices.csv) · [Lighting](watersheds/controls.csv) · [Frequency split](watersheds/split.csv)
