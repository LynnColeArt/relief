# S2 · Who owns the overlap?

The three labs separate finding a shadow, assigning it to a caster, and suppressing a false surface feature. **The dominant caster is much easier to recover than every blocker at a shared pixel.** Keep uncertain overlap out of hard depth constraints. No production maps changed.

## 1 · Real scenes and overlapping shadows

We used the validation split from Wang et al., [Instance Shadow Detection](https://arxiv.org/abs/1911.07034), [SOBA v2 release](https://github.com/stevewongv/InstanceShadowDetection). SOBA_v2.zip SHA-256 is `a1a4f2c685636e6d38c4239084905b1ccddf048a217ee7644dd3d1ac67f05b2e`. Diagnostic panels use grayscale thumbnails and mask overlays. Source annotations specify [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/). Keep source attribution with the panels.

### 126 photographs, 584 caster associations

Resize to 192 pixels on the long side and supply the individual object masks. The photo condition proposes dark pixels below 65% of a 35-pixel morphological closing outside objects. The union condition supplies only the combined annotated shadow footprint, hiding the shadow identities. No solo images enter either fit.

Fit a common shear and vertical scale by maximizing union intersection over union (IoU) over 49 projections hinged at object feet. Single assignment minimizes distance to projected support plus 0.22 times distance to the object. Joint assignment retains every projection covering an observed pixel and uses the single rule elsewhere. Nearest assigns each pixel to its closest object silhouette.

Count a reference layer as linked when its caster has uniquely the most votes inside that layer. Ties and misses fail. A link can succeed with very little coverage. Mean layer IoU weights scenes equally and penalizes spurious area.

| Evidence | Rule | Correct links | Mean layer IoU |
|---|---|---:|---:|
| Photo | Nearest | 464 / 584 | .128 |
| Photo | Single | 417 / 584 | .128 |
| Photo | Joint | 413 / 584 | .127 |
| Supplied union | Nearest | 505 / 584 | .751 |
| Supplied union | Single | 529 / 584 | .852 |
| Supplied union | Joint | 524 / 584 | .843 |

Only 82,560 of 781,385 joint photo pixel assignments match the annotations. The gallery shows road markings, terrain and dark surfaces entering the proposal. Improving the shadow observation is the immediate priority. Only 16 scenes have jointly labeled pixels at native resolution, totaling 253 pixels, with a maximum of 92 in one frame. At working resolution 18 survive and the joint rule gets none exactly right. These annotations cannot establish real overlap accuracy.

### 23 controlled composites from the photographs

Translate one of the two largest object-shadow pairs in each scene toward the other shadow. Keep the largest intersection among nine offsets with limited silhouette overlap, at least 20 shared pixels and ten exclusive pixels per layer. The resulting selection deliberately favors overlap. These are mask composites. They retain measured shadow shapes but have no newly photographed lighting. The fitter sees the union and object masks.

| Rule | Links / 46 | Mean IoU | Exact shared pixels / 2,737 | Correct among shared claims |
|---|---:|---:|---:|---:|
| Nearest | 25 | .419 | 0 | — |
| Single | 32 | .540 | 0 | — |
| Joint, common projection | 35 | .558 | 187 (6.8%) | 187 / 649 (28.8%) |
| Joint, separate projections | 25 | .451 | 151 (5.5%) | 151 / 692 (21.8%) |

Separate projections search all 2,401 pairs. Matching the union permits many wrong partitions. Keeping one projection improves both attribution and overlap. In a binary shadow, removing one caster reveals only its exclusive pixels. Simulated subtraction links all 46 layers but misses every shared pixel.

## 2 · Crossing a surface and removing objects

48 seeded three-cutout layouts, each rendered flat and across a horizontal seam at row 74. On the folded receiver the projection stretches by 1.9 above the seam. Supply the seam location and search stretches 1, 1.6 and 2.4. All runs use the union and supplied silhouettes. This is a piecewise image-space model.

| Folded scenes | Links / 144 | Mean IoU | Exact shared recall | Exact shared precision |
|---|---:|---:|---:|---:|
| Flat fit | 111 | .722 | 14.0% | 49.2% |
| Seam-aware fit | 127 | .794 | 32.7% | 64.8% |

The solver selected a bend in 43/48 folded and 20/48 flat scenes. On flat controls IoU changed from .764 to .762. A better union fit alone is weak evidence for a physical crease.

### Simulated locked camera

For a saturated single-light shadow let U be the full union and Rᵢ the union with caster i absent. U minus Rᵢ gives exclusive support Eᵢ. Pixels in U outside every Eᵢ must have multiple blockers under this model. Rank the two closest owners there using projected distance plus 0.22 times distance to Eᵢ. Compare with distance to Eᵢ alone. These layouts have exactly two owners wherever shadows overlap. Triple overlaps would defeat a fixed pair rule.

| Independent integer shifts per removal and axis | Nearest two recall | Geometry recall | Geometry precision |
|---|---:|---:|---:|
| None | 100% | 100% | 100% |
| Up to 1 px | 65.4% | 89.4% | 59.4% |
| Up to 3 px | 45.0% | 74.0% | 33.5% |

Denominator is 26,487 true shared pixels pooled across scenes. Precision uses all multiple-owner claims, including mistaken overlaps on exclusive pixels. Perfect registration is an optimistic synthetic ceiling. Registration error makes apparent overlaps along displaced edges. Even a perfect removal stack leaves the identities ambiguous when several pairs could explain a shared pixel.

## 3 · Protecting receiver relief

Run the native Natural Image kernel at radius 16 and convexity .65 on the 48 folded layouts. Compare raw height to the same unshadowed input, before display stretching. Half have an additional dark material stripe. Attenuation is 64% with known Gaussian blur. Divide by the inferred illumination, clipping to the valid linear range. Threshold uses intensity below .30 outside objects. Projected correction also requires proximity within a 9×9 dilation of the fitted projections.

| Receiver | Raw edge MAE | Threshold | Projection gated |
|---|---:|---:|---:|
| Textured | 1.491 | .198 | .322 |
| Dark stripe | 1.424 | .408 | .522 |

The threshold wins at shadow edges. Across the whole striped receiver projection reduces error from .227 to .187 relative to thresholding. The known mask recovers the reference to numerical precision. This measures relief stability under controlled relighting. Physical depth, spectral conditioning and diffusion quality remain unevaluated.

## Physical capture protocol

No locked-camera removal photographs were available. The loader was tested with generated PNGs. For three casters use eight photographs and three masks. Lock focus, exposure, white balance, camera and light. Register using static receiver features and verify subpixel alignment. Include a flat receiver, then repeat across a fold. Include separated, paired and triple shadows. Keep the same contact positions in all shots.

* Save linear 8- or 16-bit grayscale PNGs in one folder per layout. Use empty.png and full.png.
* For each name save mask_NAME.png (white silhouette), without_NAME.png (only that object removed) and solo_NAME.png (only that object present).
* The loader excludes the union of silhouettes and invalid empty samples. It uses a 0.65 intensity ratio to the empty receiver. Solo masks provide independent scoring labels. Review those labels for bounce light and penumbra. The physical loader uses a flat fit. Report folds separately.

## Replay

Build the ComfyUI bridge. The Python bench requires NumPy, OpenCV, pycocotools, Pillow, DejaVu Sans and Torch.

```sh
zig build comfy -Doptimize=ReleaseFast
OPENBLAS_NUM_THREADS=1 python3 bench/multi_shadow.py zig-out/multi-review --soba zig-out/multi/SOBA.zip
PYTHONPATH=bench python3 -m unittest test_multi_shadow test_receiver_lab test_light_lab test_orientation
python3 bench/shadow_capture.py "$CAPTURE_FOLDER" zig-out/physical.csv
```

The final command is for a physical capture when available. In owners.csv, fold.csv and captures.csv pool exact over shared for recall and exact over claimed for precision. Native counts repeat across methods. Depth.csv contains per-scene mean absolute errors for the visible receiver, shadow boundary and six columns around the material step. The two galleries show the first six eligible cases in dataset order, with at most five objects for photo panels.
