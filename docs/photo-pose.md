# Photographic pose transfer

This experiment freezes the [pose solver](pose.md) and compares its
16-bit white-near output against Multiscale on the same 512² RGB crops.
Both start from Portrait and joint Surface Ownership. If Pose declines,
its output is the unmodified ownership map. The prior batch is separate.
The registered map exists only for accepted poses.

## Interpretation

There is no measured depth. A separate MediaPipe Face Landmarker pass
evaluates crops with one detected face and all 468 projected landmarks in
bounds. The reconstruction receives neither those landmarks nor the crop
box. Pearson r compares map nearness sampled bilinearly at these points
with negative landmark z. This is agreement with a learned proxy and
cannot be compared directly with mesh detail correlation. Flat samples
have undefined r and are excluded from paired correlations.

The 2D check projects the median template landmarks from the same training
identities used to construct each pose. It reproduces the solver's
centroid and area registration. Require at least ten usable rendered
detections per view, which excludes both full profiles. Report the median
offset across four eye corners, nose tip and two mouth corners divided by
crop-manifest face box height. Eye-line yaw is a rough orientation check
from the relative depths of the outer eye corners.

A diagnostic fits a translation, rotation and uniform scale using only
the six eye and mouth points, then measures the nose error. This uses
external landmark information. It does not change any output depth or
demonstrate that the corrected surface would have accurate depth.

## Reproduction

Run from the repository root with the private pose bank and the training
landmark measurements from the [render audit](portrait.md). Use a fresh
OUT folder. The landmark pass needs MediaPipe, OpenCV and the local face
task. The other passes use NumPy, Pillow and SciPy. Keep crops, maps,
viewer and landmark files private.

```sh
zig build comfy -Doptimize=ReleaseFast
OPENBLAS_NUM_THREADS=1 python3 bench/pose_photos.py "$ROOT" "$BANK/pose.npy" "$OUT"
"$MP_PYTHON" bench/portrait/photo_landmarks.py "$ROOT" "$TASK" "$OUT/points.npz"
python3 bench/portrait/photo_agreement.py "$OUT" "$OUT/points.npz" "$MEASUREMENTS" "$BANK/pose.json"
python3 bench/portrait/photo_gallery.py "$OUT" "$ROOT" "$OUT/points.npz" "$MEASUREMENTS" "$BANK/pose.json"
```

Open index.html locally with the original volume mounted. The viewer
references original files and compares Multiscale, the registered template
and the Pose output. Gold rings are projected template points. Mint dots
are independent detections. The overlay can be toggled.

## Development run on Portabella

Of 4,204 crops, 2,796 passed the pose gate and 1,408 kept the ownership
input. The evaluator returned one complete face on 3,575 crops, including
2,329 accepted fits. Two accepted fits and four fallback cases had
undefined correlation. Median paired agreement fell from .548 to .471 on
the 3,569 comparable crops. Within accepted fits it fell from .531 to
.427, with 708 improvements among 2,327. The first crop set fell from
.566 to .463 and the second from .459 to .355 among comparable accepts.

Of the 938 accepted full profiles with landmarks, 575 had an eye-line
estimate within 30° of frontal. Of the remaining 1,391 accepted fits with
reference projections, none had median feature offset within 10% of face
box height and only 11 were within 20%. Median offset was 63.6%.
The nose alone was displaced by a median 78.8% of face height. The
eye-and-mouth similarity probe reduced this to 14.1%, improving placement
in 1,389 cases. This is a post hoc 2D diagnostic using external detections.
Revisit registration before using the pose maps as training targets.
