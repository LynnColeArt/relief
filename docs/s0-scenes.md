# S0 · A basket and a corridor

First development run at a06e783. Eight 512 × 384 inputs, two scene
families. The tests isolate specific failures. They cannot estimate general
accuracy. No solver weights or defaults changed.

## The silhouette helps most where the background is busy

The patterned basket has three overlapping spherical surfaces, a loop,
a cylindrical rim and a flat front with printed weave. Portrait marked
96.8% of the frame as subject and warned of an uncertain boundary. Mask
intersection over union was .309. On the same geometry against uniform
green it reached .770. On the random background it fell to .304.

Changing only the patterned basket's Portrait input mask to the true
foreground union reduced mean absolute distance error from .492 to .062
on our fixed scale. Correct orders rose from three to seven. The remaining
reversal put the rim behind the rear fruit (−.063 versus true +.34).
The true mask supplies a valuable external constraint. It contains no
internal order labels and the fruit still blend together.

Scene makes a different mistake. With the patterned background the handle
wins against a neighboring patch by .158. On the plain background it loses
by .244. The RGB values on the handle and its depth never changed. The
partition went from 152 to 52 regions and accepted junctions from 15 to
five. Both runs reported zero conflicts. Repeat with fixed partitions
before attributing the reversal to either segmentation or voting.

Natural writes local height variation onto the flat printed basket front
(standard deviation .263 in native height units). On a fixed background
crop the same statistic goes from zero on plain green to .362 on patterned
green and .661 on noise. These are local measurements, independent of the
gallery contrast setting. The flat print control uses the entire basket RGB
unchanged. Scene consequently assigns six false orders to a single plane.
No single-image rule can separate both interpretations in this control.

## The post moves correctly while the room stays wrong

The camera looks along a box with a flat end wall. Four comparisons test
the post and four test recession. All four post tests passed on both sides
of the frame, even with the vertical prior disabled. They are correlated
observations of one object. The textured corridor gives these margins.

| Near sample versus far sample | Known | Scene | Vertical zero |
|---|---:|---:|---:|
| Ceiling toward end wall | +.59 | −.208 | .000 |
| Floor toward end wall | +.59 | +.207 | .000 |
| Left wall toward end wall | +.20 | +.012 | .000 |
| Right wall toward end wall | +.20 | +.012 | .000 |
| Post versus back wall | +.84 | +.108 | +.064 |

The floor probe was moved off a grout line during development. The original
centerline probe tied. Both the single-patch choice and the edge threshold
below merit sensitivity tests. With all decorative lines removed, every
recession comparison ties. Automatic Architecture returned unchanged on all
eight inputs. Its existing upright facade model has no obligation to fit
a room.

The default Scene map finds 83% of the thresholded corridor depth cuts,
but only 4.7% of its predicted cuts match truth. With vertical zero those
numbers become 47% and 57%. The default adds many strong steps along
surface markings. Inspect the maps before using them as generation controls.

## Baseline counts

Each cell gives correct / reversed / unresolved comparisons out of eight.
The checks are hand-selected development probes. Use pairs.csv to see
which passed. A count alone conceals whether a solver recovered shape.

| Method | Patterned basket | Plain basket | Corridor | Moved post |
|---|---:|---:|---:|---:|
| Scene | 6 / 0 / 2 | 3 / 3 / 2 | 5 / 1 / 2 | 5 / 1 / 2 |
| Vertical zero | 5 / 1 / 2 | 3 / 3 / 2 | 4 / 0 / 4 | 4 / 0 / 4 |
| Scene → Ownership | 6 / 0 / 2 | 3 / 4 / 1 | 5 / 1 / 2 | 5 / 1 / 2 |
| Portrait | 3 / 0 / 5 | 4 / 1 / 3 | 0 / 3 / 5 | 0 / 3 / 5 |
| Portrait → B3 → separated bands | 3 / 1 / 4 | 5 / 1 / 2 | 0 / 3 / 5 | 0 / 3 / 5 |
| Portrait with supplied truth mask | 7 / 1 / 0 | 7 / 1 / 0 | — | — |

## Replay and interpretation

Use Zig 0.16, NumPy, Pillow, PyTorch CPU operations and DejaVu Sans
(regular and bold). Run from the repository root with a fresh output path.

```sh
zig build comfy -Doptimize=ReleaseFast
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 bench/test_s0.py
python3 bench/s0.py zig-out/s0-replay
```

The fixtures use point samples, analytic normals in right/down/away
coordinates and simplified shading without cast shadows. The basket uses
orthographic visible height patches rather than a solid physical assembly.
The corridor uses pinhole depth along the optical axis. Normalize basket
distance by 300 and corridor distance by (z − 2) / 10. Absolute errors
include arbitrary offset and scale differences. Compare within a fixture.
For orders subtract the near 7 × 7 patch median from the far median. Count
absolute differences ≤ .02 as ties. For the flat print report false orders
separately. Cuts are adjacent distance jumps above .08, matched within one
pixel in either direction on the same edge orientation. Empty denominators
are blank. This diagnostic does not match edges one-to-one.

Each planes.npz retains camera z, normalized truth, IDs, normals, automatic
distance maps, raw Natural height and support, Portrait mask and Ownership
colors. The supplied-mask result has a distinct key. Natural display clips
0.5 + height / 8 to the unit interval. Its scale has no global ordering
meaning. The manifest records probe locations, timing scope and status.
These timings are single calls, unsuitable for performance claims.

White-near PNGs were checked to half an 8-bit code and spectral PNGs
against native RGB bytes after reload. This checks file fidelity only.
The connected ComfyUI inventory exposed no depth conditioner for a paired
generation trial. Neither format has demonstrated diffusion fidelity here.

## Next experiment

Freeze the basket RGB foreground and vary the surrounding pattern. Cross
known cuts with known order relations and score untouched fruit pairs.
For the corridor, provide plane masks and test shared contact constraints
with the post excluded. Keep the current post checks as regressions.
Leave one lab slot open. A candidate is measuring recession across strips
instead of single patches to quantify sensitivity to painted seams.
