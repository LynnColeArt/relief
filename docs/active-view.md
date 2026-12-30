# G18–G21 · Where should the camera move?

**Move across the shading gradient on the basket rim.** Before seeing any side view, the planner selected up. That resolved all 15 flat/raised trials there. Left and right each left all 15 unknown. A direction is useful only relative to a patch, plausible offsets and a noise floor. A uniform patch can remain unknown no matter which way the camera moves.

These are non-neural development experiments. All side views are simulated. The query center is supplied. Travel is controlled, and a translating camera is assumed. A similarity registration cannot establish that physical translation occurred. In these tests flat means consistent with the support plane against the sampled alternatives. Never infer physical flatness from a missing match.

## G18 · Registration

Use eight basket probe neighborhoods and four fixed locations on each of the four original photo textures, each 128 × 128. Move a radius-eight disk over an identical underlying design. In addition to parallax, apply a four-pixel support translation, 0.45 degree rotation, 1.002 scale and Gaussian noise σ 6 in byte units. Test flat and eight-pixel offsets in eight directions. [Registration](../bench/active_view.py) uses forward and backward Lucas–Kanade corner tracking and robust similarity fitting, with inlier count, fraction and spatial coverage checks.

[368 of 384](active/registration.csv) registrations passed. Median center error was .021 px and the 95th percentile was .059 px on accepted trials. All 16 failures were on one bust background patch. These are support alignment errors. Depth accuracy also depends on texture and visibility.

## G19 · Multiple raised pieces

Place six disks of radius 12 at the rim, handle, red fruit, front, opening and green fruit. Rotate offsets 2, 5 and 8 through three assignments. Use opposing views on both axes with estimated registration. Compare [G17](local-plane.md) including its fallback against [per-pixel competition](../bench/multi_layer_lab.py) over 1–12 pixels. For each displacement take the weaker improvement in each opposing pair and the better axis. Require positive local evidence and a 5 × 5 mean gain above three before a median filter.

| Condition | Exact raised pixel offsets | Correct piece medians / 18 | Extra raised pixels |
|---|---:|---:|---:|
| G17 clean | 49.8% | 10 | 0 |
| Local clean | 55.7% | 14 | 0 |
| G17 noisy | 27.4% | 4 | 0 |
| Local noisy | 28.2% | 7 | 24 |

[Per-region measurements](active/layers.csv) count each assignment separately. The local method still loses much of the low-contrast interior. Zero in these maps includes unsupported pixels. They are diagnostic maps only.

## G20 · One view to choose the next

For each of eight camera moves and each positive offset (2, 4, 6 or 8 pixels), predict two 7 × 7 patches at the displaced destination. The stationary prediction samples the destination on the print. The raised prediction transports the reference center in the opposite direction to the camera. Rank directions by the **minimum** mean squared RGB separation over offsets. [Scores](active/choices.csv) report square roots in byte levels. Angles increase clockwise from right. The algorithm never sees a side view when ranking. Ties use the first direction, which can carry zero evidence.

Compare the registered observation with both predictions. A hypothesis needs RMS separation ≥10. A positive match requires moving RMS error ≤14 and squared-error improvement exceeding half the squared separation. The opposite inequality vetoes motion. Flat requires every offset to be visible and vetoed in at least one observation, with stationary RMS error ≤14 everywhere tested. Missing evidence remains unknown. The inner patch must stay visible. Thresholds are development choices.

[360 matched trials](active/summary.csv) cover 24 textures, five offsets including zero and three noise draws. Replay every direction with the same noise in each trial. Report state classification separately from offset estimation.

| Camera policy | Correct states | Unknown | Incorrect states |
|---|---:|---:|---:|
| Right | 150 | 210 | 0 |
| Uniform, expected | 172 | 188 | 0 |
| Best fixed in hindsight, up-left | 198 | 162 | 0 |
| First-view choice | 224 | 136 | 0 |
| Any successful direction in hindsight | 243 | 117 | 0 |

The planner confirmed 33/72 flats and 191/288 raised cases. Ranking supported offsets by largest improvement over the flat prediction made 32 offset errors. Selecting the smallest moving residual instead reduced this to five on replay, with unchanged state counts. This revision followed inspection. No claim of independent generalization follows from these repeated textures.

## G21 · Repetition and movement budget

Add uniform, striped, slanted and tiled centers with textured outer support. Over 783 trials (29 patches, integer offsets 0–8, three seeds), a search of even positive offsets resolved 396 with one planned move. Testing every integer resolved 474 versus 331 moving right. A second direction selected to complement weak predictions raised 474 to 481. Fixed periodic textures can repeat at an entire period. An oblique move can challenge those coincidences.

A separate replay allows one retry of length 1–4 times the original translation. Eliminate alternatives already vetoed and favor the move covering the most remaining alternatives above threshold, breaking ties by weakest separation. Skip the retry if none is informative. The same movement scale applies to support translation and predicted parallax. The first decision is never revised after a confident call. Registration failures count as unknown.

On the 725 cases with offsets 0, 2, 4, 6 and 8 and five seeds, the coarse planner resolved 465 on its first move, 507 with a same-length retry policy and 623 with flexible travel. On the red fruit it chose four times the travel toward the upper left, recovering all 15 cases at offsets 4, 6 and 8. Flat and two-pixel red cases remained unknown. The uniform patch stayed unknown. Its constant region extends 44 pixels from center so even the longest search cannot see the textured border within the predicted patch.

**Small offsets exposed a false-flat failure.** Add half- and one-pixel displacements for 1,015 trials total. Compare 2–8 in steps of two with .5–8 in half steps, both with flexible travel.

| Search | Correct flat / 145 | Correct raised / 870 | False flat | Unknown |
|---|---:|---:|---:|---:|
| Coarse | 110 | 530 | 28 | 347 |
| Fine | 73 | 681 | 0 | 261 |

All 28 errors came from half-pixel protrusions. The fine replay recovered 83/145 of those and left 62 unknown. It also withheld 37 more genuinely flat cases. Of 495 attempted fine retries, 78 failed registration. Flatness below the tested resolution remains open. The bank was expanded after seeing failures and the renderer and estimator share interpolation assumptions. Test independent captures, partial occlusions and motions between grid points before considering integration.

## Reproduce

Use the G8 owner output directory with four source PNGs and the G14 environment. The first command creates OUT. The summary groups decisions by angle or planner, aliases by bank and policy, and travel and fine by maximum allowed travel. Offset errors apply only to runs that emit offset estimates.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python bench/active_lab.py OWNERS OUT
python bench/registration_lab.py OWNERS OUT
python bench/multi_layer_lab.py OUT
python bench/alias_lab.py OWNERS OUT
python bench/travel_lab.py OWNERS OUT
python bench/active_summary.py OUT
python -m unittest discover -s bench
python -m unittest test_relief_photo
```
