# G14–G17 · Which pixels leave the print?

On the [G13](plane-evidence.md) rim failure, the final estimator recovered **197 of 197 raised pixels** at the correct eight-pixel displacement. The other 196,411 pixels stayed flat. Noise reduced recovery to 181 with zero extras. This requires registered observations from multiple directions and a dominant support. The estimator searches for a single positive layer. Zero means no supported exception and includes unknown regions. Keep it experimental.

## G14 · Local motion

The synthetic control has one central image and two opposing views per tested axis. Shift the reference by four pixels plus eight on a disk, use G13's nearest visible surface and scanline fill, then undo the known support translation. Test eight locations at radii 8, 16, 32 and 64 plus an all-flat negative. Add independent Gaussian noise of σ 6 byte levels to side images in a paired stress run. The mask and offset enter rendering and scoring only. These controls assume perfect registration and equal camera steps. The larger disks can be clipped by the frame or search margin.

[Search](../bench/local_plane.py) offsets 0 to 12 in one-pixel steps. Compare mean absolute RGB errors on each side grid and pull them back to reference coordinates. A stationary pixel can be hidden in either view, so take the smaller error. For a protrusion use the mean of both errors. Sum the improvements over axes, average over 5 × 5 windows and require a gain of two byte levels. Median filter the displacement and abstain at the search margin.

| Rim, radius 8 | Clean hits | Noisy hits | Clean / noisy extras |
|---|---:|---:|---:|
| Horizontal | 0 | 0 | 0 / 0 |
| Vertical | 143 | 134 | 0 / 0 |
| Both axes | 136 | 119 | 0 / 0 |
| G17 projection | 197 | 197 | 27 / 36 |
| G17 opposing confirmation | 197 | 181 | 0 / 0 |

Horizontal motion follows the nearly constant intensity along the rim. Vertical motion crosses the shading gradient. Across [32 pieces](local-plane/axes.csv), mean intersection over union (IoU) was .573 horizontal, .627 vertical and .802 combined on clean views. All six flat runs stayed flat.

## G15 · How much motion is enough?

[Subpixel sweep](local-plane/subpixel.csv) uses 88 × 88 crops and a different renderer. A translated disk reveals a continuous copy of the same print underneath. Bilinear sampling of premultiplied color and coverage allows fractional motion. Test offsets from zero through nine in eighth-pixel increments, including G17 refinement and the destination fallback. The same interpolation family renders and scores the views. This is an optimistic simulation. The following are mean rim IoUs for one clean run and five noisy runs per displacement.

| Relative shift in pixels | .125 | .25 | .5 | .75 | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | 0 | 0 | .396 | .558 | .736 | 1 | 1 | 1 |
| Noisy | 0 | 0 | 0 | .071 | .172 | .458 | .800 | .948 |

The clean rim first cleared .5 IoU at .75 px. With noise it took four pixels among the sampled shifts. There is no general threshold. The low-contrast red fruit location failed throughout the noisy sweep.

## G16 · Physical printed board

The available Middlebury 2006 Monopoly stereo pairs show an actual folded printed board and a protruding wooden object. A matched capture of the basket and its physical print was unavailable. This is a separate [physical test](../bench/board_lab.py) of local plane ownership. It does not validate the synthetic camera sweep on a real basket.

Take exposure 2, views 1 and 5, the three illuminations, and a manually selected board interior x [104,370), y [12,314). Compute SGBM disparity on full frames. Robustly fit two affine facets with a common vertical fold by scanning hinge locations and iteratively reweighting residuals. Keep measured offsets above three disparity pixels and replace the rest, including invalid samples, with the fitted board. Separately fit the same model to structured-light reference disparity for scoring. Define positives above three pixels and printed negatives within one pixel of reference support. This model-dependent scoring excludes ambiguous boundaries.

| Light | Raised recall | False positive rate on print | Raw → fitted mean absolute error, px |
|---|---:|---:|---:|
| First | 99.7% | 1.1% | .285 → .245 |
| Second | 99.5% | 2.2% | .451 → .327 |
| Third | 37.5% | 5.8% | 1.599 → 1.358 |
| Median disparity | 99.4% | 1.4% | .357 → .258 |

[Errors](local-plane/board.csv) compare the same valid pixels within each row. The classification is the threshold decision used to build the fit. A median across lights rescued the third-light failures but did worse than the best single pair. The fold persisted around x 230–239.

## G17 · Confirm boundaries at the destination

Estimate the dominant positive offset by the median of the measured pixels. Within five pixels of that support, project each candidate into the side views. Ask whether the translated reference explains the observation better than the stationary print at the destination. A total gain above six recovers the perimeter but also adds false relief. For each added pixel require both signs of at least one axis to improve by more than 1.5 times the view's median absolute channel error. These development thresholds were examined on the rim. No disk shape is fitted.

Across [all 32 clean cases](local-plane/reprojection.csv), mean IoU rose from .802 to .960 after projection and .982 with confirmation. Confirmation reduced total extras from 3,335 to six. With noise the respective IoUs were .456, .578 and .530. Conservative confirmation traded coverage for fewer extras (3,381 to 11). Only 17 noisy cases cleared .5 IoU after confirmation.

**Failure discovered during the sweep.** When the print behind a moving piece is identical, the reference position can look flat in one view at every pixel. At eight pixels the initial search then found no rim. When there are no seeds, search the destination improvements directly. For each shift take the stronger axis's weaker vote, smooth on 5 × 5 windows and require a mean above three. Select the shift with the largest summed positive excess, retain positive votes in those windows and run confirmation. This fallback assumes a single displacement.

[Additional trials](local-plane/verify.csv) used 96 × 96 crops, ten fresh noise seeds, three locations and two rendering models. At eight pixels, the rim averaged 182.8 hits and no extras with scanline filling. With the continuous underlying print, the fallback raised mean recovery from zero to 187.3 hits with 0.9 extras. No positive detections appeared on the flat controls. The red location remained undetected. Seeds repeat across conditions and the fallback was developed after observing the failure.

Next, test unknown registration and several independently moving depths. Persist uncertainty where nothing is observable. A physical basket and print capture should include motion across the rim and calibrated stationary background points.

## Reproduce

Use the [G10 environment](plane-evidence.md) with a built node and the physical data directory containing Monopoly.zip. Monochrome and spectral exports share the same estimated field. The synthetic display scales 0–12 pixels, and the physical display scales 24–40 pixels of disparity.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python bench/local_plane_lab.py OUT
python bench/subpixel_lab.py OUT
python bench/board_lab.py PHYSICAL OUT
python bench/reproject_lab.py OUT
python bench/verify_plane_lab.py OUT
python -m unittest discover -s bench
python -m unittest test_relief_photo
```
