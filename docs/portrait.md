# Relief Geometry ControlNet · Portrait v0.1

## Scope

The Scoundrill heads pilot pairs a neutral FLAME2023Open mesh render
with a diffusion-generated appearance at each of twelve views. It covers
1,000 synthetic identities. All 12,000 photo hashes were unique.
The audit verifies the control maps and photo hashes against the recorded
metadata, then evaluates agreement in the original 512 × 512 projection.
It does not establish pixelwise 3D accuracy, real portrait performance,
visual realism or permission to redistribute the generated corpus.

| Partition | All | Single face in both | Strict | Shortlist | Shortlisted identities |
|---|---:|---:|---:|---:|---:|
| Training | 9,600 | 7,772 | 3,135 | 2,677 | 760 |
| Validation | 1,212 | 981 | 421 | 359 | 99 |
| Test | 1,188 | 961 | 376 | 312 | 92 |
| Total | 12,000 | 9,714 | 3,932 | 3,348 | 951 |

The shortlist is a review queue. No photographic pair has been given
verified geometry labels. The model input adapter has passed a gradient
check. No diffusion weights have been optimized.

## Projected alignment

We use MediaPipe Face Landmarker in independent image mode, retaining a
pair only when each side yields one face. The detector is a learned audit
tool external to the Relief reconstruction library. For the 29 specified
landmarks across eyes, nose, mouth and jaw, measure Euclidean distances
without fitting any transform. For every sampled point of the longest
source silhouette, search ±12 pixels along its normal for the strongest
RGB transition over four pixels after 1D Gaussian smoothing. A response
must be at least 16 in RGB8 Euclidean units. The denominator includes weak
edges. Background halos and internal features can mimic the silhouette.

| Proposed screen | Median | P90 | Each region median | Contour coverage |
|---|---:|---:|---:|---:|
| Strict | ≤4 px | ≤8 px | ≤6 px | ≥75% within 4 px |
| Coarse | ≤6 px | ≤12 px | ≤9 px | ≥75% within 8 px |

These are engineering thresholds. No downstream SDXL quality threshold
has been measured. 3,932 passed strict, 3,657 more passed coarse only,
2,125 failed both and 2,286 were unscorable. Of the latter, 1,961
were full profiles. A profile-specific verifier is needed.

The shortlist requires the correct source to have lower median displacement
than at least 18 of 20 randomly shuffled same-view sources within its own
partition. Draws may repeat. This favors identifiable shapes and familiar
camera angles. View 08 (+10° pitch) contributes 727 shortlisted examples
while view 10 (+45° yaw, −10° pitch) contributes 13. Neither full profile
contributes any. Preserve the identity partitions and account for this bias
when evaluating a prototype.

## Negative controls

Shuffling landmarks alone while retaining the **correct** silhouette
passed strict on an average of 713.3 views per shuffle across all splits.
This isolates landmark ambiguity. In a separate full mismatch control on
961 scorable test pairs, pairing a different same-angle head including
its own silhouette passed strict 0 times. Moving both landmarks and the
silhouette eight pixels right also passed 0 times. The matched baseline
passed 376 times. These checks cover gross mismatches, not subtle anatomy
changes. The same detector on both images can make correlated errors.

## Geometry and adapter

The encoder rebuilds the neutral mesh from the recorded identity coefficients.
It uses the original camera and visibility rasterizer. R is the archived
near-white orthographic depth, checked at every pixel. G stores the signed
residual after mask-normalized Gaussian smoothing at σ = 8 px, mapped by
0.5 + 0.5 tanh(residual / 6 mm). B stores signed mean curvature from the
mesh cotangent Laplacian with barycentric areas, convex positive, mapped by
0.5 + 0.5 tanh(H / 60 m⁻¹). Open boundary vertices use zero curvature.
The rasterizer interpolates curvature in homogeneous coordinates. Background
is (0,128,128). These PNGs are numerical inputs with no color transfer.
The fixed template caption is a placeholder for review.

The experimental adapter adds a zero-initialized 2 → 16 convolution
on centered G and B to a frozen three-channel input convolution fed
replicated R. The 288 new parameters preserve the unmodified depth
path exactly. On one training map the local Union ProMax conditioning
stem produced identical 320 × 64 × 64 features and both new channels
received nonzero gradients from a squared-feature probe. This checks
only the input stem. A full denoising training loop and comparison
against depth alone remain future work.

## Reproduce on Golden Goddess

From the Relief checkout, set HEADS to the Scoundrill head solver checkout
at c59a0b76f3eb0192c4b09c55e7019e9376551a68. The mesh renderer is imported
from that checkout. Keep raw images, landmarks and weights outside Git.

```sh
export HEADS="$HOME/projects/scoundrill-head-solver"
V="$HOME/projects/videomaker"
P="$V/.venv/bin/python"
H="$HEADS/.venv/bin/python"
TASK="$V/ComfyUI/custom_nodes/ComfyUI-LivePortraitKJ/media_pipe/mp_models/face_landmarker_v2_with_blendshapes.task"
OUT="$HOME/relief-portrait-replay"
export NUMBA_CACHE_DIR="$OUT/numba" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd bench/portrait
"$P" measure.py "$HEADS/data" "$TASK" "$OUT"
"$H" screen.py "$OUT"
"$P" controls.py "$HEADS/data" "$OUT"
"$H" encode.py "$HEADS" "$OUT"
"$P" adapter.py "$HEADS/models/comfy-flame/controlnet/diffusion_pytorch_model_promax.safetensors" "$OUT"
"$H" report.py "$OUT" --data "$HEADS/data"
"$H" -m unittest discover
```

The generated report embeds private examples from the training split.
The view and pair archives are for local review. Inspect lighting, eye
artifacts, silhouette halos, background clutter and expression changes
before admitting targets. Keep validation and test identities out of training.
