# G50–G53 · From a single photograph to a drainage network

**Keep the drainage graph diagnostic.** The distance remaining along a stream carries useful height information when we know which way it flows. Inferring that direction from the same shading we want to correct can amplify errors. We saw this even with north-up overhead views, which avoid much of the occlusion in [the mountain-front experiments](ridges.md). No changes to production depth, spectral encoding or diffusion defaults.

## G52 · What survives when we discard elevation?

We compare two routes. The first extracts a network from a single aerial image using the local lighting estimate below. The second takes the same steps on a reference elevation grid. Both discard all heights before reconstructing. The second route measures what a correct network can encode. It has access to the answer during graph extraction.

Median Spearman correlation with elevation on the first 12 test tiles, scored separately per tile. Larger is better. Each row starts from scratch.

| Reconstruction | Photo graph | Reference graph |
|---|---:|---:|
| Distance to a channel | .133 | .341 |
| Channel distance relative to divides | .125 | .268 |
| Channel distance + downstream confluence count | .050 | .486 |
| Channel distance + downstream path length | .039 | **.569** |
| Same length values shuffled among channel pixels | .085 | .230 |
| Combined without divides | .034 | .518 |
| Combined with divides | .029 | .560 |

Using the reference network, divides raise mean gradient-direction agreement from .594 to .619 (median across tiles), and the full model slightly beats path length alone on that measure (.611). Using the photo, adding 0.4 times the combined graph to the local shading reconstruction reduces median height correlation from .272 to .242. The graph reflects the assumptions of its parent surface.

| Inferred graph | Channel F1 | Confluence F1 | Divide F1 |
|---|---:|---:|---:|
| Local lighting | .424 | .208 | .299 |
| Roll estimated surface 75 pixels horizontally | .274 | .115 | .229 |
| Invert relief | .215 | .037 | .174 |

Channel locations carry signal above both controls. A nearby channel can still drain to an entirely different outlet. F1 uses a 3-pixel tolerance for channel and divide masks and maximum one-to-one matching within 5 pixels for confluences. The shift is a spatial control with a wrap seam. Neither control gives a calibrated chance probability.

### Construction

Smooth each height field at σ=2 pixels. Route each cell down the steepest positive drop per unit length among eight neighbors (D8). Flats, pits and cropped paths with no lower neighbor terminate. Accumulate contributing area in topological order. A channel needs 80 upstream cells including itself. Two or more incoming channels mark a confluence. Mark both sides of four-connected boundaries between different terminal catchments of at least 240 cells each. These are potential flow paths at one resolution. Dry gullies, real depressions and cropped watersheds are possible.

Use channel distance d and divide distance r capped at 48 pixels. Smooth d and d/(d+r+1) at σ=3. At the nearest channel pixel retrieve remaining path length and number of downstream confluences, then smooth each at σ=9. Standardize each field. Combine them with weights .7, .3, .5, .5 respectively. The no-divides control puts the whole first unit of weight on d. Shuffling uses seed 386. These are relative height hypotheses with embedded spatial coordinates, not a unique inversion of an abstract tree.

### Can we recover the missing slope?

Exploratory follow-ups pool all 24 non-development tiles, using the G53 chromaticity correction. Score the fraction of nonterminal channel pixels whose endpoint after up to 16 steps is lower on the reference surface. Each variant scores its own paths.

| Surface | Interior sinks | Channel F1 | Downhill fraction | Height rank |
|---|---:|---:|---:|---:|
| Photo | 70 | .425 | .577 | .264 |
| Fill depressions from boundary | 0 | .465 | .573 | .256 |
| Replace fitted plane with reference plane | 69.5 | .437 | .658 | .608 |

Priority flooding changes a median 17.4% of cells (the per-tile `changed` column repeats this comparison across variants). It enforces exits but cannot tell where water should go. Even subtracting just the reference plane from the reference surface leaves channel F1 at .883 yet yields only .315 height rank when reconstructed from that graph.

Remove a fitted plane and try eight equally spaced rising directions, each with tilt standard deviation .7. Score mean log(1 + downstream confluences) over channel pixels, assigning zero to paths ending in an interior pit within 48 steps. Treat the outer six pixels as border. Select the highest score without checking elevation.

| Residual supplied | Within 90° | Within 45° | Selected height rank | Best of eight using reference scores |
|---|---:|---:|---:|---:|
| Photograph | 12/24 | 5/24 | .129 | .591 |
| Reference terrain minus plane | 19/24 | 14/24 | .874 | .971 |

The first result matches the half-circle chance expectation. The second uses privileged local shape. The gap between selected and best candidates suggests a useful next test. Trace independent visible Y-junctions directly in image space, withhold one tributary per junction, and score whether each candidate predicts its approach direction. Abstain when lighting changes reverse the vote. Test on new regions before using it to move any surface.

## G50 · Local lighting domains

Estimate a dominant gradient axis from second moments, resolve its sign toward the southern half-plane, and clip the angle to [0.55, π−0.55] radians measured from east toward south. Mix 40% global and 60% local angle (σ=28). Project normalized intensity onto the negative light direction and integrate with a regularized Poisson solve on a reflected grid.

On synthetic hillshades of the test terrain with smoothly varying azimuth, median local relief correlation is .519 for one estimated light, .710 for local lights and .781 for the supplied directions. On real photographs it falls from .579 global to .508 local. A fixed southern light leads on broad height rank (.403 vs .271 global and .272 local) in this split. Texture and slope orientation can masquerade as illumination.

## G51 · Two physical lights

Ten [DiLiGenT objects](https://sites.google.com/site/photometricstereodata/single), two calibrated captures each. Choose near-opposite horizontal components at similar elevations from metadata. Correct lamp intensities and take the ratio to cancel common diffuse reflectance. This estimates the normal angle projected along the lighting baseline under approximate perpendicular cancellation. Reject a vanishing baseline. Use supplied masks, compare with ground-truth normals and exclude dark or severely imbalanced pairs for the matched comparison.

Median per-object absolute angular error falls from 17.93° with one light and uniform reflectance to 6.15° with two lights at 78.6% median coverage. Without intensity rejection the pair scores 7.23°. This is a physical control on objects. We have no calibrated mountain relights here.

## G53 · Transfer to twelve additional tiles

Regress log brightness against quadratic log chromaticity and subtract 75% of the fitted signal. Neutral material changes remain ambiguous. Median rank goes from .246 global to .279 corrected, and relief correlation from .478 to .506. The fixed southern prior now scores .244 rank. Combining its broad field with finer global and corrected estimates gives .238. From that multiscale surface, channel distance scores .106, connected reconstruction −.035, and restricting the connectivity correction using nearby alternate channels and distance from pits gives .075. Fusing the latter back into the surface scores .204. No reliable improvement over shading.

## Data and replay

Six development tiles, two offset tiles per area for G50/G52 (a,b), then two further offsets per area for G53 (c,d). These are spatial holdouts in the same six areas. Results do not establish generalization to new regions or oblique camera depth. All scores exclude a 12-pixel margin except graph construction, sink and path diagnostics. Relief correlation uses residuals after σ=15 smoothing. Direction is mean cosine between smoothed gradients. Elevation comparisons use relative height within each tile. No neural models enter the experiments.

[USDA/USGS National Map imagery](https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer) and [Mapzen elevation](https://registry.opendata.aws/terrain-tiles/) share a zoom 13 tile grid. See [terrain credits](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) and [Terrarium format](https://github.com/tilezen/joerd/blob/master/docs/formats.md). Imagery dates, registration, vegetation and effective resolution can differ. The elevation-derived networks are proxies, not surveyed streams. [Input coordinates and hashes](basins/inputs.csv) identify this run. DiLiGenT.zip SHA256 is `d13f54e1bcd3da9cc19e2ececc5ad1a768784448a7fbb9d4428dc64f86c3e9f9`.

Use the Python bench environment with NumPy, SciPy, OpenCV, Pillow and curl. The optional viewer needs the built ComfyUI package for the native spectral palette. The viewer covers the first 18 tiles. Move over any panel to follow the two possible paths from one starting point. Exported estimate and full maps use local shading and its graph respectively, standardized per tile with white higher. The spectral files encode those same hypotheses. They have not been evaluated as diffusion controls.

```sh
D=zig-out/g50
python bench/basin_data.py "$D"
python bench/basin_eval.py "$D" "$D/stats"
python bench/basin_pair.py zig-out/DiLiGenT.zip "$D/stats/pair.csv"
python bench/basin_transfer.py "$D" "$D/stats"
python bench/basin_outlets.py "$D" "$D/stats"
python bench/basin_tilt.py "$D" "$D/stats"
python -m unittest discover -s bench
zig build comfy -Doptimize=ReleaseFast
python bench/basin_view.py "$D"
```

[Height](basins/height.csv) · [Networks](basins/network.csv) · [Lights](basins/light.csv) · [Pairs](basins/pair.csv) · [Transfer](basins/transfer.csv) · [Outlets](basins/outlets.csv) · [Tilt sweep](basins/tilt.csv)
