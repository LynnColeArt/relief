# Appearance transport through occlusion

**Keep markings in material coordinates, remember earlier observations and protect reliable detail while sampling.** In a controlled reveal with the target RGB withheld, sampler protection raised fine-detail correlation on a printed face from .280 to .854 and on a handwritten number from .159 to .899. This requires accurate correspondence. A two-pixel position error cut the label score to .509.

## What moved

We used photographic textures from [Middlebury 2006](https://vision.middlebury.edu/stereo/data/scenes2006/) Cloth3 and Rocks2, with synthetic geometry. The cloth is an orthographically viewed cylindrical strip. For arc length s and curvature k the projected horizontal position relative to the center is sin(ks)/k and the depth offset is (cos(ks) − 1)/k, with the flat limit handled separately. Shading varies with the normal. A cropped numbered stone translates and rotates on a nearer layer. Its boundary is a manual polygon. Material coordinates and which surface is in front are known. The stone covers the cloth. We did not test cloth self-contact or infer a 3D mesh from a generated image.

The rest pose establishes visibility. Move translates the panel and rotates the stone. Bend reduces projected width by curving the panel. Cover moves the stone across the face. Reveal reverses curvature and moves the stone away. These are independently sampled keyframes, with no temporal diffusion model. All runs use the [fixed-seed model setup](fixed-diffusion.md), depth strength 1, 448 × 512, Euler, 20 steps, CFG 7, image-to-image denoise .45 and seeds 1701, 6019 and 23887. The prompt mentions a patterned panel and stone without describing the face or writing.

There were 39 sampled outputs across the main comparison, withheld reveal, mask and offset experiments, plus nine VAE-only controls. A paired workflow replay reproduced both 1701 sampler outputs exactly. The measurement is signed Pearson correlation of grayscale detail after subtracting a σ 3 pixel Gaussian. It measures registered strokes, not semantic identity or percentage recovered. Results average the three seeds. This is one controlled arrangement.

## 1 · How much does registration matter?

The first 24 samples receive a rendered target initialization or its blurred version. They test how much detail survives generation even with excellent conditioning. After sampling, project each visible target material coordinate back to the most recent reference view. Require all contributing bilinear taps to belong to the same surface. Search earlier reference frames for missing coordinates. These are clean observations, never recursively generated textures. Replace high frequencies using a normalized Gaussian separately on each valid surface. Leave unobserved pixels unchanged. This prevents the stone’s detail from bleeding into neighboring cloth through the filter.

| Moving sequence | Visible face | Number | Whole foreground |
|---|---:|---:|---:|
| Blurred initialization | .157 | .010 | .171 |
| Full initialization | .298 | .140 | .394 |
| Fixed-pixel detail copy | .281 | .213 | .423 |
| Checked optical flow | .366 | .113 | .425 |
| Known warp, no source visibility check | .713 | .973 | .839 |
| Known warp, previous view only | .749 | .973 | .861 |
| Known warp, earlier views available | .897 | .973 | .903 |

The last five rows are post-processing of the same full-initialization samples. The printed face scored .905 after translation and .908 after bending with memory. During cover only 612 face pixels remain visible versus 16,184 just before cover, so that pose's .857 rests on a small fragment. Hidden face pixels are excluded. Fixed-pixel copying leaves a ghost of the number at its former location. The previous-view visibility test made zero direct writes into newly exposed regions. This property applies to the transfer stage, not to diffusion's own inventions.

## 2 · Can the print reappear without target RGB?

The six withheld reveal samples use only the known destination depth, earlier RGB observations and their coordinates. For missing surface pixels fill with the mean observed color of that surface. The face region has 3.7% coverage using cover alone, 100% with rest as a fallback. The label remains observable in both. Ground-truth reveal RGB enters only scoring and the comparison sheets in this experiment.

| Reveal method | Face | Number |
|---|---:|---:|
| Last view only, sampled | .026 | .160 |
| Earlier view available, sampled | .280 | .159 |
| Earlier view + latent noise mask | .854 | .899 |
| Earlier view + RGB detail after ordinary sampling | .904 | .975 |
| Earlier view, VAE round trip without sampling | .907 | .928 |

The mask uses high contrast in the archived appearance, independent of the scoring windows. Erode each observed layer by seven pixels. Threshold smoothed absolute high-pass above .032, dilate by six pixels and feather at σ 2. Feed the inverse as a ComfyUI SetLatentNoiseMask. It protects 42.8% of foreground on average by mask weight. The mean absolute RGB change from initialization fell from .073 to .040 across the foreground. This preserves source content by limiting edits. It also protects some surface shading and texture. A latent mask cannot guarantee exact pixel boundaries.

Post-transfer explicitly copies registered detail. The masked branch often preserves the broader drawing more convincingly even where its high-frequency score is lower. See the dog's muzzle and collar in reveal-1701.jpg. The two approaches were evaluated separately.

## 3 · Correspondence stress test

Shift appearance and protection together horizontally within the correct silhouette. Use the original samples where the shift crosses a layer edge. The correct destination stays fixed.

| Offset | Face | Number |
|---|---:|---:|
| 0 px | .854 | .899 |
| 2 px | .725 | .509 |
| 6 px | .192 | −.309 |

A misplaced but legible number can score poorly. This test specifically measures attachment to the intended surface point. The effect is severe for narrow strokes.

## 4 · When the geometry is unknown

OpenCV DIS flow between the previous clean RGB and current generated view gave 27.1% of shared correspondences within three pixels. Requiring forward/backward agreement under two pixels raised that to 55.8% among accepted points, retaining just 29.4% of shared points. It still accepted 9.9% of points newly exposed relative to the last view. Target layer masks are supplied for the final compositing stage only. These results do not support automatic transport from unconstrained generated RGB.

A separate physical test uses rectified first-light views 1 and 5 of Aloe, Flowerpots, Rocks2 and Cloth3. Both photographs are available to the matcher. Estimate horizontal disparity in both directions with StereoSGBM and compare to withheld reference disparities. The dataset's third-size maps use three levels per pixel. Evaluate within the common search domain, requiring valid depth and agreement within one disparity pixel for shared points. For target points whose projected source is at least three disparity pixels nearer, count accepted matches as potential leakage. The rates are scene means, with different accepted subsets.

| Matching rule | Shared coverage | Within 1 px among accepted | Hidden points accepted | Detail correlation |
|---|---:|---:|---:|---:|
| One way | 98.7% | 96.3% | 53.0% | .949 |
| Reciprocal within 1 px | 96.1% | 97.2% | 27.4% | .957 |
| Reciprocal + local checks | 88.2% | 98.7% | 10.7% | .970 |

The local checks require disparity spread below two pixels and mean grayscale mismatch below 12 codes over 5 × 5 pixels. Rocks2 still accepted 26.4% of hidden points. This is a cross-view matching control, not a bending experiment. Real camera motion with stable appearance was easier than predicting correspondence after generation.

## Replay

Use the existing Relief bench environment and ComfyUI model files. The small paired workflow bundle contains three prepared PNG inputs. Put them in ComfyUI/input, load transport-pair.json and choose the same model files as the previous lab. The upper branch samples normally and the lower branch protects detail. The standalone graph uses stock nodes and precomputed inputs. The Python code computes the correspondence and mask.

To rebuild from the previous surface-identity inputs, set the isolated server's input directory to the absolute run path. Omit --server to rescore existing samples in the result bundle. The stereo control needs the original third-size archives.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=zig-out/transport
S=http://127.0.0.1:8194
python3 bench/transport_lab.py "$D/run" --source zig-out/identity/run --server "$S"
python3 bench/transport_score.py "$D"
python3 bench/transport_reveal.py "$D" --server "$S"
python3 bench/transport_protect.py "$D" --server "$S"
python3 bench/transport_offsets.py "$D" --server "$S"
python3 bench/transport_stereo.py zig-out/physical "$D"
PYTHONPATH=bench python3 -m unittest test_transport
```

Next, test local registration refinement with explicit uncertainty around thin strokes and occluding contours. Reject uncertain matches before freezing pixels. Extend to unobserved backsides, repeated folds and longer sequences with only generated observations.
