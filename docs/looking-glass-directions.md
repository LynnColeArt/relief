# Looking Glass II · directional attention

[Study III](looking-glass-transport.md) tests which parts of the neighboring patch affect depth.

The [first study](looking-glass.md) assigned six heads to the nearest of
seven simple filters. The winning local Gaussian was a poor approximation.
Inspection of the sphere trace suggested a simpler operator that the first
dictionary lacked. Read one adjacent token.

![Directional replacement and lighting sweep](looking-glass-directions.png)

## Frozen rule

For patch p and head h, replace the learned weighted aggregation by

    y_h(p) = V_h(clamp(p + δ_h))

where V is the head's current learned value field. Offsets describe the
key read by the query. Coordinates increase to the right and down. Clamp
each coordinate at the grid boundary. On the 37×37 grid, a step is one
14-pixel patch. The selected offsets were fixed from the previous sphere
observation before testing the other shapes and reference crops.

| Block.head (zero based) | Read | δ |
|---|---|---|
| 1.1 | right | (+1, 0) |
| 2.3 | left | (−1, 0) |
| 3.1 | down | (0, +1) |
| 3.4 | up | (0, −1) |
| 3.5 | left | (−1, 0) |
| 4.5 | right | (+1, 0) |

The first four had the same peak offset in all 52 averaged 7×7 windows
(plane, 48 analytic renders and three head views). The last two each
deviated once. Windows average 31² interior queries per input, with
no renormalization for the displayed peak. A peak does not characterize
the full distribution or all individual queries.

## Direction versus smoothing

The symmetric part of a shift S is (S + S⁻¹)/2 in the interior. Its
antisymmetric part (S − S⁻¹)/2 is a centered difference. Reversing the
offset flips the sign of that difference while preserving the average.
Here S⁻¹ denotes the opposite shift away from boundaries. Replicated
boundary conditions make the finite-grid shift noninvertible.

Compare the centered Gaussian (σ one patch), equal averaging over opposite
neighbors, directed reads and their reversal. A second control calibrates
each head's mean 7×7 spatial weights on a single uniform gray plane,
normalizes the retained mass and applies those fixed stencils everywhere.
The even version averages each kernel with its 180° rotation. All these
interventions replace patch queries only and omit the class key. The
class query, learned values, output projection and rest of the model
remain active. This is an intervention study, with no inference speed
claim. Hooks still compute the original attention.

Mean signed Pearson correlation with analytic nearness over 16 light
directions per shape follows. The shifted ellipsoid and rippled dome use
azimuths halfway between the sphere sweep angles and off-center framing.
Masks omit grazing angles. All 48 scenes use matte diffuse shading.

| Replacement | Sphere | Ellipsoid | Rippled dome |
|---|---:|---:|---:|
| Original | .978 | .854 | .951 |
| Gaussian | .383 | .614 | .761 |
| Opposite-neighbor mean | .472 | .654 | .857 |
| Reversed reads | −.433 | .089 | −.352 |
| Directed reads | .975 | .872 | .963 |
| Fixed plane stencil | .978 | .906 | .956 |
| Even plane stencil | .535 | .694 | .912 |

Across sphere angles the directed rule had zero negative scores. The
Gaussian had five, the opposite-neighbor average four and reversed reads
sixteen. At 90° the native model scored .993, Gaussian −.636 and directed
reads .976. For comparison, restoring ranks 1, 2, 4 and 8 of the learned
minus Gaussian **head output** via its right singular vectors gave −.610,
−.403, .868 and .993. This decomposition is recomputed per intervention
and needs learned attention. It is distinct from a spectrum of attention
weights.

## Transfer

We rerendered floating depth and used the [same face masks and σ4
detail](multiscale.md) as earlier. Network outputs were resized to 512²
before scoring. Below are medians on 312 development views of 92
identities. Three example views had been inspected previously.

| Method | Depth vs mesh | Facial detail vs mesh | Depth vs original | Detail vs original |
|---|---:|---:|---:|---:|
| Original | .931 | .697 | 1 | 1 |
| Gaussian | .859 | .445 | .962 | .667 |
| Directed reads | .934 | .695 | .999 | .993 |
| Fixed plane stencil | .932 | .693 | .998 | .989 |
| Reversed reads | −.067 | .266 | .147 | .364 |

For directed reads the paired mean change from original was +.00692 in
depth (95% identity bootstrap +.00568 to +.00822) and −.00372 in facial
detail (−.00515 to −.00215). Similar global output can hide lost detail.

The 284 private Joint gallery JPEG previews were center-cropped to squares
before inference. No ground truth was available. Median agreement with
original depth was .99864, with .98557 on σ4 residuals excluding a 16-pixel
border. The worst depth agreement was .823. The fixed plane stencil had a
higher minimum of .954. Directed reads beat Gaussian agreement on 282/284
depth maps and 284/284 detail maps. Agreement here measures fidelity to
the model, including its errors.

## Implication for Relief

Keeping signed neighborhood information separate until evidence can be
combined is a testable design choice. Opposite heads generally operate on
different learned values and sometimes in different blocks. This experiment
does not establish that their outputs form a gradient of raw luminance,
or that a standalone shift can estimate depth. The next test should keep
opposite responses separate in a classical solver and measure signed
accuracy under relighting.

## Reproduce

Use the pinned model, checkpoint and environment from [study I](looking-glass.md).
Run from the repository root with the renderer environment and a fresh
OUT directory. HEADS is the renderer root. GALLERY contains numbered
subdirectories with source.jpg. The analytic suite can run alone without
the heads option, renderer or gallery. The statistics script checks any
optional render and reference tables present.

```sh
D=bench/looking_glass
export PYTHONPATH="$UPSTREAM:$PWD/bench"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$D/test_directions.py"
python3 "$D/directions.py" "$WEIGHTS" "$OUT" --heads "$HEADS/data/flame-comfy-dns-1000-v2"
python3 "$D/direction_heads.py" "$WEIGHTS" "$HEADS" "$AUDIT/geometry/review.jsonl" "$OUT/render.csv"
python3 "$D/direction_refs.py" "$WEIGHTS" "$GALLERY" "$OUT/refs.csv"
python3 "$D/direction_stats.py" "$OUT"
python3 "$D/direction_plot.py" "$OUT"
```
