# S2 · Which object cast the shadow?

**Use shadow evidence to rank hypotheses. Keep it out of hard depth constraints for now.** A common projection carries useful information in real photographs. It also accepts painted copies and sometimes assigns a merged shadow to one object. Preserve the receiver through a lighting change in both grayscale and spectral outputs.

These are development experiments. Production maps and ComfyUI are unchanged. No diffusion generations or downstream fidelity measurements were made.

## 1 · Association

### Real photographs

The local DiLiGenT pmsData archive provides ten objects, each photographed at 96 lighting positions. These are repeated observations of ten setups. Each photo shows one target. The retrieval question is which supplied silhouette best predicts the dark region outside the object. Cluttered multi-object attribution remains open.

At 153 × 128, exclude the bottom 32 rows and the dilated union of **all ten** foreground masks in every frame. This prevents the shape of a hole in the observations revealing the answer. It sacrifices much of the compact shadows. Treat the remaining table and backdrop as one receiver. Threshold grayscale below 38% of the visible row's 80th percentile. This is a dark-region proposal and can include folds or other objects. No reference cast-shadow mask is available for scoring segmentation.

Split by alternating names in the code. Five labeled objects at the corresponding lamp index calibrate a shared image-space projection. Rank the other five against each query from their group, then swap roles. The lamps have slightly different measured directions across objects. No light vectors enter retrieval. The projection maps height h above the silhouette foot to horizontal displacement a h and projected height b h. Search 13 shears and seven scales by summed intersection over union (IoU) on calibration objects. Score ties fractionally.

| Five candidates, 960 queries | First choice correct |
|---|---:|
| Uniform guess | 20.0% |
| Reverse fitted horizontal shear | 21.1% |
| Closest projected area | 30.4% |
| Optimize projection separately for each candidate | 30.7% |
| Shared projection | **40.4%** |

The shared projection adds ten percentage points over area. Free fitting lets wrong objects explain too many shadows. Reversing the shear removes almost the whole gain over chance. The aggregate mixes silhouettes, sizes and camera placements. The setup cannot isolate pure shape recognition.

Require 80 dark pixels, IoU ≥ 0.35 and a lead ≥ 0.08. **160 of 213 accepted matches were correct** (75.1% precision, 22.2% coverage, 16.7% correct and accepted over all queries). These are exploratory thresholds.

| Object | Correct / accepted | Object | Correct / accepted |
|---|---:|---|---:|
| Harvest | 53 / 53 | Pot 1 | 43 / 46 |
| Buddha | 15 / 25 | Cat | 13 / 18 |
| Bear | 13 / 20 | Cow | 7 / 12 |
| Pot 2 | 7 / 14 | Goblet | 6 / 18 |
| Reading | 3 / 6 | Ball | 0 / 1 |

Harvest and Pot 1 supply 96 of 160 successes. The other eight together achieve 64/114 (56.1%). At lamp 036 Buddha is called Pot 2. At lamp 012 a small fragment correctly selects Pot 2. The gallery shows the observed proposal, winning projection and projection of the known silhouette, all under the same exclusion. Gold marks evidence and dark gray marks excluded pixels.

Remove the true caster from each five-way ranking while keeping the same projection and common exclusion. The four remaining distractors still pass the gate in **142/960** cases (14.8%, absent_accept in the data). This tests a missing candidate with a visible shadow.

A simpler cue survives more often. Where the measured horizontal light component exceeds 0.15 in magnitude, the dark region contains ≥80 pixels and its centroid lies over eight pixels off center, the opposite side predicts the light's horizontal sign in **515/574** cases (89.7%). This is a conditional diagnostic using calibration for evaluation. It neither certifies a caster nor estimates full azimuth.

### Three simultaneous synthetic casters

48 seeds per condition, three supplied cutouts, independently thresholded receiver pixels, one fitted projection per scene from 18 proposals. Match connected regions of at least 30 pixels against each projected mask. A unique reference requires over 80% support from one caster and less than 20% from each other. Mixed components count against precision. Count a recovered caster only once per scene. The gate uses the same IoU and lead as above.

| Condition | Correct / accepted components | Unique casters recovered |
|---|---:|---:|
| Clean | 144 / 144 | 144 / 144 |
| Projection bends at a receiver seam | 126 / 126 | 126 / 144 |
| Middle shadow missing | 96 / 96 | 96 / 96 |
| Painted replica | 96 / 144 | 96 / 96 |
| Middle caster under opposite light | 49 / 83 | 49 / 144 |

On all 146 clean components, nearest foot gets 109 right and projection gets 146 before abstention. The clean renderer and fitter share a cutout model. The paint pair has identical pixels and noise with different physical labels. All 48 painted replicas pass. A single image cannot distinguish this pair without extra assumptions. Split illumination frequently merges shadows. A single-owner rule loses both contributors.

## 2 · Plane evidence without calibrated reflectance

Render the existing pinhole corridor with trim, a contrasting rear and panel, 24 light headings and two reflectance conditions. Infer plane labels from the monochrome room fit. Normals follow the axis-aligned room assumption. Compare opposing median readings under ambient plus clamped directional shading. Divide each reading by the extreme assumed reflectances 0.65 and 1.35. Vote for an axis sign only if the resulting intervals are disjoint.

With varied reflectance the room fit passes 16/24 scenes, averaging over 99.8% pixel agreement when accepted. Only 14 of 32 possible axis signs survive uncertainty, all correct. Known labels yield 18/48 reliable signs. The forced known-label estimate misses one. Equal reflectance gives perfect forced signs with known labels, yet the wide uncertainty bound rejects every vote. The automatic room fit fails all 24 equal-reflectance cases, where unlit adjoining planes lose contrast. It also abstains on the supplied Long Room input panel, a resized photograph from the review sheet. There is no evidence here for general real-room calibration.

## 3 · Illumination boundaries

32 sequences per condition, each with 17 quadratic patches, known ambient and initial light, additive noise σ = 0.002 and varying boundary position. Fit the normalized odd response to position. Its coefficient is H times the transverse light divided by axial light. A coefficient jump above 0.12 marks a candidate light change. Hold the last estimated curvature tensor H fixed for one patch, solve for the new light and refit subsequent patches. Keep surface continuity.

An 80° azimuth step triggers 32/32 times. Mean brightness misses all 32. Re-estimating light reduces dome/saddle classification errors from 294 to zero across 544 patches. No directional triggers occur on the other tested sequences. A gain drop and a matching paint change produce identical readings and both trigger brightness in 32/32. This test assumes locally stable, invertible curvature and a single light step. A joint change of shape and light remains unresolved. No depth jump was inserted or dense continuity measured.

## 4 · Curvature boundaries

Use the two transverse-sign candidates from the existing quadratic fit. Split the dynamic program only when two patches on each side agree within their side, switch sign across the boundary and each has a residual advantage above 0.003. This relaxes curvature continuity only.

| Principal axis angle to light | Exact cuts / 32 | Wrong patch types before → after |
|---|---:|---:|
| 0.31 radians | 32 | 0 → 0 |
| 0.025 radians | 12 | 250 → 161 |
| Aligned | 0 | 241 → 241 |

No extra cuts occurred. With aligned light, changing the transverse sign leaves the measured odd response and squared curvature unchanged. The aligned constant and switching sequences share noise and pixels. Even the constant case incurs 459/544 errors when forced to pick a sign. Report uncertainty until independent evidence arrives.

## Next experiment

Collect multi-object photographs on one flat receiver with one locked camera. Capture a full scene, then remove each caster in turn, plus an empty receiver. Use differences only for reference masks, including shared shadows. Evaluate on the full single frame with held-out scenes. Compare nearest contact, a shared projection, and multiple light hypotheses with explicit missing-caster and mixed-owner states. Measure false accepted links and spurious depth edges across the receiver before testing diffusion conditioning.

## Replay

Use the existing Python bench environment with NumPy, OpenCV, Pillow and DejaVu Sans. The two optional inputs enable the real photograph tests. The sheet is the original 2310 × 2200 Natural Image grid.

```sh
PYTHONPATH=bench python3 -m unittest test_receiver_lab test_light_lab test_orientation
OPENBLAS_NUM_THREADS=1 python3 bench/receiver_lab.py zig-out/receiver \
    --diligent zig-out/DiLiGenT.zip --sheet "$NATURAL_SHEET"
```

In photos.csv use held, held_area, held_free, mirror and held_accept for the five-way experiment. Unprefixed correct, area, free and accepted are a separate ten-way leave-one-out diagnostic where nine competing objects also calibrate the projection. In synthetic.csv component zero records scene totals and owner −1 marks ambiguous or unsupported regions. Plane failures remain in planes.csv with empty scores. patches.csv counts wrong determinant signs per sequence.
