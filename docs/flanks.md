# G58–G61 · Which valley owns a mountainside?

**Keep routing experimental.** On a clean winding ridge we can recover the catchment and reconstruct asymmetric cross-sections. On aerial images the detector often supplies no usable channel at one or both ends. A smooth surface can still connect the wrong features.

We repeated the [G54–57](watersheds.md) 24 overhead tiles and added 12 different locations in the same six areas. Each image estimate uses one RGB exposure. [Tile coordinates and hashes](flanks/inputs.csv) identify the [USGS imagery](https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer) and [Mapzen terrain](https://registry.opendata.aws/terrain-tiles/) used for evaluation. See [terrain credits](https://github.com/tilezen/joerd/blob/master/docs/attribution.md). These grids describe potential flow and may differ in date and registration. Fresh locations are a spatial check within familiar regions. Strict crossings, reach matching, guarded fitting and paired sections were added after inspecting the initial results.

## G59 · Ownership

Start five pixels to either side of a reference crest along its cross-ridge curvature axis. Require both samples below the crest and two reference flow paths that encounter channels at least 12 pixels apart. Stop each reference path on its first D8 channel cell. This gives 41,460 repeat and 22,690 fresh pairs. Nearby probes overlap. We report medians of per-tile rates. The scoring probes use known locations to isolate assignment. They do not require that the image actually found the crest. The separate seen_pair column restricts scoring to probes with a detected crest within three pixels.

Seed all image channels simultaneously. Multi-source Dijkstra propagates their labels uphill on the eight-neighbor grid. An edge costs its length, plus six times that length for touching a ridge, plus 22 times any drop in standardized height. The strict variant also checks the two corners of diagonal steps and raises the barrier multiplier to 10,000. It permits escape from closed components. Reconstruction uses physical lengths along the chosen paths, excluding penalties. A pair passes when both predicted endpoints are within five pixels of the corresponding reference entries.

| Both sides correct | Repeat | Fresh |
|---|---:|---:|
| Nearest detected channel | 2.6% | 1.7% |
| Ridge barrier only | 2.7% | 1.6% |
| Barrier and slope | 2.4% | 1.6% |
| Strict barrier and slope | 2.5% | 1.5% |
| Reference channels, nearest | 16.1% | 21.8% |
| Reference channels and ridges, barrier only | 19.1% | 22.8% |
| Reference geometry including height, strict | 24.3% | 26.8% |

Only 27.0% and 25.5% of pairs have *any* detected channel within tolerance at both ends. Even among those, proximity and crossing penalties are weak selectors. We also snapped predictions within three pixels of a reference channel and allowed paths to meet within 16 steps of each starting point, excluding target pairs that already converge within that limit. Fresh paired success was 3.0% nearest and 2.9% routed. Retaining only dark lines below a local shading trend and using global light gave 3.8%. This variant changes several assumptions at once.

[Endpoint results](flanks/owners.csv) · [Strict crossings](flanks/strict.csv) · [Reach diagnostics](flanks/reach.csv). In the reach file baseline reuses nearest labels to accompany an unmodified G53 shading field.

### Why even correct ownership can miss the volume

Two vertical valleys bound a cosine-profile mountain. Its crest moves up to 36 pixels left and right of center over 128 rows. Compare normalized height RMSE against the analytic field. Neither the cubic interpolator nor the distance solve sees the cosine heights.

| Maximum displacement, continuous crest | Correct side | Height RMSE |
|---|---:|---:|
| Nearest distances | 82.3% | .1305 |
| Soft barrier | 82.7% | .1238 |
| Strict barrier | 100% | .1237 |
| Both anchors on a common section | 100% | .0075 |

A strict barrier keeps assignments on the correct side. The distance to the nearest crest pixel still shortens the reconstructed flank when the crest curves away. For each pixel the section test chooses the shorter horizontal or vertical span bracketed by unlike traces with no intervening trace. It interpolates with 3u² − 2u³, u the fraction from valley to crest, and smooths globally. This synthetic geometry favors horizontal sections. On the photographs only 44.7% of fresh pairs had both assignments available. Among those, accuracy fell from 2.0% nearest to 0.6% by section. The surface substitutes midheight where unsupported.

Opening a 28-row gap drops strict synthetic ownership to 91.7%. Adding one false channel drops it to 50.3%. Next test curved sections guided by local normals, with explicit abstention on incomplete or conflicting anchors. Include rotated and branching controls before interpreting success on axis-aligned profiles.

[Analytic controls](flanks/controls.csv) · [Photographic sections](flanks/spans.csv)

## G58 · Light polarity

Pool the signed southward derivative at independently detected dark channel pixels over σ=24. Expect a negative derivative in southern light. Reverse the local sign only for opposing evidence above .15 standardized units. Use the sign to select crests and a softened sign to orient shading relief. On synthetic fresh hillshades, the inferred sign is correct on 94.8% of pixels in southern light, 11.8% in northern light and 55.4% in mixed light. Marking real drainage locations in the mixed control raises it to 59.6%. This rule strongly favors the southern prior. On fresh photos, median elevation rank falls from .142 under fixed southern lighting to −.011 with local reversals. The G53 global-angle comparison scores .237.

[Lighting controls](flanks/lighting.csv)

## G60 · Continuous integration

Route to valleys and, with slope reversed, to ridges. Cap both lengths at 24 pixels and form the signed relative distance used in G56. Fit a single field by minimizing squared residual plus 16 times squared discrete Laplacian with reflecting boundaries. A cosine transform diagonalizes the solve. Add the standardized result to local shading at gain .4. This suppresses artificial seams without changing the fitted field's mean. It does not guarantee metric volume or correct topology.

| Fresh tile median | Extreme curvature | Flank imbalance | Tilt-free curvature | Crests retained |
|---|---:|---:|---:|---:|
| Routed before smoothing | .689 | .134 | .248 | 42.0% |
| Routed after smoothing | .159 | .132 | .251 | 42.6% |
| Nearest after smoothing | .160 | .134 | .248 | 42.4% |
| G53 global lighting | — | .167 | .401 | 49.8% |

Extreme curvature is the 99th percentile absolute Laplacian of a standardized height map, excluding 12 pixels around the tile. It can include real edges. See [cross-sectional measures](watersheds.md) for the 20-pixel flank tests. With reference inputs, nearest and routed curvature correlations were .662 and .659. Even with excellent traces, route length does not fully determine the shape.

[Continuous surfaces](flanks/geometry.csv)

## G61 · Fixed-seed oblique transfer

Five images, three seeds (1701, 6019, 23887), three geometries and two encodings give 90 generations. The original cornfield uses the saved G38 skyline and the supplied photograph. The other [four mountain sources](peaks.md) use the G38 outline detector. Use G46 foreground boundaries where available. Inside this band add .038 times tanh(field / 1.5) to the G42 axis depth, fading from zero three pixels inside the boundaries to full strength at 15 pixels. All controls preserve the original depth outside that band. The monochrome and luma-preserving spectral arms use identical geometry. Neither strict nor guarded follow-ups were generated.

Relief stays non-neural. Only the downstream ComfyUI evaluation uses SD 1.5 and depth ControlNet. Every graph starts from empty latent noise and loads only maps. We audited saved workflows and control echoes. Grayscale echoes were uniformly one 8-bit level darker than their inputs. Spectral echoes matched exactly. All monochrome arms shared this offset. Sampling used 20 Euler steps, CFG 7 and strength 1.

| Mean generated edge support | Skyline | 32 px below | Peaks | Saddles |
|---|---:|---:|---:|---:|
| Axis mono | .741 | .184 | .795 | .944 |
| Nearest mono | .807 | .303 | .803 | .821 |
| Routed mono | .809 | .309 | .801 | .841 |
| Axis spectral | .872 | .290 | .898 | .952 |
| Nearest spectral | .846 | .326 | .838 | .934 |
| Routed spectral | .835 | .327 | .827 | .937 |

Scores average scene-seed rows with available measurements. The peak and saddle scores use automatically detected extrema, averaging local support within each row first. Edge density away from the skyline also rises. Clouds and vegetation can satisfy the metric. On the cornfield the mono skyline values were .798, .958 and .957 respectively. Some outputs replace distant terrain with green hills. Tre Cime developed arch-like structures and the Matterhorn showed stacked snow ledges. The interior changes can influence the entire generated composition. No production change is warranted.

[Generation scores](flanks/transfer.csv)

## Replay

Use the [previous environment](basins.md), original field at zig-out/g/input/field.png, G38 field-original.png and G42 source JPEGs. For generation use an isolated ComfyUI instance with the G58 run folder as input and the existing fixed_diffusion checkpoints. Omit the server option to produce maps alone. The audit and viewer need completed generations.

```sh
D=zig-out/g58
mkdir -p "$D/stats" "$D/run"
python bench/basin_data.py zig-out/g54 --dual
python bench/basin_data.py "$D/data" --ownership
python bench/flank_score.py zig-out
python bench/flank_control.py "$D/stats/controls.csv"
python bench/flank_strict.py zig-out
python bench/flank_reach.py zig-out
python bench/flank_spans.py zig-out
zig build comfy -Doptimize=ReleaseFast
python bench/flank_photos.py zig-out "$D/run" --server http://127.0.0.1:8194
python bench/flank_transfer.py "$D"
python bench/flank_view.py "$D"
python -m unittest discover -s bench
```
