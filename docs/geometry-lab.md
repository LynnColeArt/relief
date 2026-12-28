# G1–G4 • A single photograph across scales

The cleanest gain came from imposing a supported surface model. Combining three resolutions expanded the area affected by junctions but sometimes made ordering worse. Keep these fits experimental. The Zig solvers and ComfyUI defaults remain unchanged.

## G1 • Where the library junctions went

Elvira reported 374 regions and 27 accepted junctions at 512, then 410 and two at 1024. Feeding the [four supplied PNGs](geometry/inputs.sha256) directly into the built bridge with sRGB, scale 400, vertical .65 and area resizing in linear RGB reproduced the collapse with different counts. I cannot assign identities to the exact 25 in her run. The following audit follows the 29 in this replay. There are no reference occlusion labels for these photos.

| Library long side | Regions | Default inner radius | Accepted | Accepted at radius 3 |
|---:|---:|---:|---:|---:|
| 256 | 162 | 3 | 8 | 8 |
| 384 | 274 | 3 | 18 | 18 |
| 512 | 367 | 3 | 29 | 29 |
| 640 | 460 | 4 | 3 | 30 |
| 768 | 546 | 5 | 7 | 40 |
| 896 | 635 | 6 | 1 | 50 |
| 1024 | 453 | 7 | 2 | 39 |

The [detector](../src/solver/scene.zig) starts with three label transitions around a grid vertex. Two square contours at r and 2r must each have three runs with a foreground run within one sample of a half turn. The same ordered triple must survive both tests. The [audit](../bench/junction_audit.py) checks accepted counts against Zig on every native pass. [All stages and scenes](geometry/counts.csv)

Of 783 eligible vertices at 1024, 561 failed the inner run count and 157 failed the inner arc lengths. Another 57 failed the outer run count and six failed the outer lengths. Two survived. This explains why the graph sees so little evidence despite hundreds of regions.

For each accepted 512 vertex, search within six pixels of its doubled position for the furthest passing stage. Of 29, **22 have no eligible vertex nearby**, five fail inner run count, one fails outer run count and one passes nearby. This spatial test permits many-to-one matches and cannot prove surface identity. Even at radius three only one old location has a nearby pass. Most of those 39 detections belong elsewhere. [Point-by-point log](geometry/locations.csv)

**Frozen segmentation control.** Duplicate each 512 label into a 2 × 2 block. At radius seven and tolerance one, nine junctions survive. At radius six and tolerance one, 17 survive. Scale both the original radius and tolerance by two and all 29 reappear at their exact doubled positions. On independently segmented 1024 labels those same settings give just six passes. Two losses coexist. The contour rule changes its relative tolerance, and segmentation changes the local boundaries. Counts alone cannot validate occlusion geometry. [Frozen controls](geometry/frozen.csv)

## G2 • Detail transfer

Apply Fusion's actual cosine filter to the displayed Natural map with lighting held fixed. Measure the ratio of residual to input DCT amplitude in each wavelength band before display normalization. The residual carries effectively all 2–24 px amplitude. It carries 58% at 24–48 px in the library, 56% on the apples, 48% in the field and 45% on the bust. From 48 px up the contribution is effectively zero. Fusion supplies those wavelengths from its geometry input. The filter can discard both useful shape and spurious shading. The measurements isolate frequency transfer and cannot distinguish those two. [Band measurements](geometry/transfer.csv)

## G3 • Surface hypotheses

At 512 px the S2 contact and arc tests recover all three synthetic room layouts and three fruit caps on each synthetic basket. For photos, long oblique segments agree on a library focus at (255.9, 266.4) in a 512 × 387 frame. An assumed rectangular tunnel converts that focus into approximate inverse depth. Its dimensions are heuristic. The circular Hough fallback proposes six separated caps on the basket. This leaves much of its woven body and ownership unresolved. The portrait mask is accepted only for a plausible area and limited bottom contact. It still captures some shadow. The field falls back to the region prior. Parameters were explored on these development photos. [Models and coverage](geometry/models.csv)

## G4 • Joint fit and boundaries

For each scale subtract its vertical region prior from the ordered white-near output. Resize these signed corrections to the 512 grid by nearest neighbor. Average nonzero corrections at 256, 384 and 512, allowing opposite signs to cancel. The votes share an input. Coverage is the fraction with absolute correction above 1e-6.

| Photo | 512 only | Pooled | Opposing signs |
|---|---:|---:|---:|
| Library | 22.5% | 45.4% | 6.8% |
| Basket | 1.4% | 21.3% | 0.3% |
| Field | 9.5% | 58.7% | 0.9% |
| Bust | 2.4% | 17.0% | 0.0% |

For anchor A, Natural N and λ = (96 / 2π)², minimize ‖Z − A‖² + λ‖∇(Z − .26 N)‖² by a cosine transform. Joint uses the surface plus pooled corrections as A. Single uses the 512 correction. Protected adds the complete surface after fitting corrections alone, preserving discontinuities and any baseline mistakes.

Seven nonflat S0 fixtures supply eight ordinal tests each. Score median 7 × 7 patches at a .02 margin. Cuts exceed .08 between neighbors with one pixel tolerance. Average cut recall, precision and mean absolute error equally over fixtures. Absolute errors compare displayed scales without fitting. [Measurements](geometry/metrics.csv)

| Method | Correct / 56 | Reversed | MAE | Cut recall | Precision |
|---|---:|---:|---:|---:|---:|
| Natural | 28 | 14 | .376 | .715 | .204 |
| Scene | 35 | 6 | .378 | .657 | .260 |
| Prior + pooled corrections | 35 | 8 | .378 | .729 | .216 |
| Matched Fusion | 43 | 7 | .377 | .704 | .233 |
| Surface alone | 48 | 8 | .117 | .984 | .899 |
| Single | 54 | 0 | .162 | .222 | .436 |
| Joint | 52 | 0 | .161 | .223 | .436 |
| Protected | 48 | 7 | .132 | .964 | .530 |

All surface-based variants get all 24 corridor comparisons right. Joint leaves four basket comparisons unresolved. Protected sharply improves boundary recall but introduces seven reversals. On the deliberately flat print with identical basket RGB, joint invents seven orders and protected eight. The photograph alone cannot settle this ambiguity.

## Paired diffusion

48 external ComfyUI outputs use SD 1.5 with depth ControlNet at strength 1, 20 Euler steps, CFG 7 and seeds 1701 and 6019. Each photo keeps its prompt and aspect ratio rounded to multiples of eight. Score against the 512 source using [the existing edge and texture metrics](../bench/diffusion_score.py). Means cover eight photo-seed pairs per arm. Protected variants were added after inspecting the first 32 outputs. [All samples](geometry/diffusion.csv)

| Map | Layout alignment | Fine alignment | Texture correlation |
|---|---:|---:|---:|
| Natural | .530 | .364 | .515 |
| Matched Fusion | .490 | .306 | .397 |
| Joint mono | .518 | .395 | .541 |
| Joint spectral | .432 | .387 | .624 |
| Protected mono | .516 | .384 | .503 |
| Protected spectral | .460 | .356 | .448 |

Joint mono improved layout on the basket and bust on both seeds. The library varied with seed and the field lost layout on both. Joint spectral best preserved the spatial distribution of texture energy. Its signed fine-detail correlation was near zero. The sampler can invent or relocate markings. These are small development comparisons, with a depth conditioner receiving spectral RGB directly. Keep Natural as the reference. The next experiment should preserve individual supported depth cuts while weakening coarse votes crossing ownership boundaries.

## Replay

Use the [photo CLI](../README.md) for a single input. The full bench used Zig 0.16.0, NumPy 2.0.2, Pillow 10.2.0, PyTorch 2.4.1, SciPy 1.15.3 and OpenCV 4.12. Place the four PNGs in INPUT with the names listed in the checksum file. The sampler is optional. For new samples configure an isolated [ComfyUI instance](fixed-diffusion.md) with RUN as its input directory. Omit --server to rescore saved outputs.

```sh
zig build comfy -Doptimize=ReleaseFast
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 bench/geometry_lab.py INPUT RUN
python3 bench/geometry_diffusion.py RUN --server http://127.0.0.1:8194
python3 -m unittest test_relief_photo
python3 -m unittest discover -s bench
```
