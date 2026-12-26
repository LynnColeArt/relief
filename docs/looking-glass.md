# Project Looking Glass · first operator study

[Study II](looking-glass-directions.md) tests directed neighbor reads on the six local heads.

Can a familiar image operator replace a learned spatial relationship?
On these synthetic inputs, a head's resemblance to a Gaussian filter
was a poor guide to which heads could be replaced together.

![Sphere and light sweep](looking-glass.png)

## What we measured

We ran [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2/tree/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf)
in FP32 on Golden Goddess (GB10, PyTorch 2.12.1+cu130, no xFormers).
We used its relative depth checkpoint and upstream preprocessing on
518² images. Compare with the Zig Natural solver in automatic mode
(radius 16, convexity 0.65) and, where applicable, the same solver with
known light azimuth. Neither the pose bank nor the joint portrait solver
participates. The neural network is a lab instrument only.

The 20 cases comprise four calibration inputs (flat plane, sphere,
six-cycle horizontal variation and painted stripes), a relit sphere, a
textured sphere, a shadow and its painted twin, nine corrugations and
three views of one synthetic identity. The shadow and paint assign the
same multiplicative field to illumination and albedo respectively.
Both systems give identical output on these identical observations.
The duplicate is excluded from aggregate head statistics.

Signed Pearson r uses relative nearness on the inner sphere (height above
one quarter radius), central 90% in each wave dimension, or nonzero
rendered label. Constant truth has undefined r. Separate output scales
make raw standard deviations incomparable between solvers.

| Target | Depth Anything | Relief Natural | Natural with supplied light |
|---|---:|---:|---:|
| Sphere 225° | .961 | .398 | .398 |
| Sphere 45° | .988 | .024 | .398 |
| Textured sphere | .947 | .283 | .283 |
| 6 cycles, horizontal variation | −.024 | −.984 | .984 |
| 12 cycles, diagonal variation | .002 | −.994 | .994 |
| 32 cycles, horizontal variation | .004 | −.995 | .995 |

Natural's automatic upper-left sign prior conflicts with the rightward
light on these waves. Supplied azimuth is extra information. At 90° to the
light the signed first-order cue vanishes and the manual output is flat.

## Observing and intervening

The model contains 24,785,089 parameters. Hooks record shape and RMS for
248 distinct tensor-returning module names per case. A reused name keeps
its last output. The optional sphere snapshot includes block and decoder
activations and all twelve attention tensors, six 1370² matrices per block.
These hooks do not enumerate every functional operation. Recomputing
softmax(Q Kᵀ / 8) V at each projection input gave zero maximum absolute
error. Hooked and unhooked depth agreed exactly across all 20 inputs.

For image queries, condition each attention row on image keys, separately
recording class-token mass. Score a row p against filter q by the
Bhattacharyya coefficient Σ√(pᵢqᵢ). Average across patches and calibration
images, choosing one operator per head. Candidates are identity, uniform,
Gaussian spatial widths 1 and 6 patches, Gaussian intensity similarity
(width .12), its product with the wide spatial kernel, and gradient
similarity (width .06). Intensity is mean sRGB over each 14² patch.
The median selected affinity on the 15 distinct test inputs was .833.

For each test image and head, replace its patch outputs before the learned
projection by zero, the uniform mean of patch values, or the selected
filter applied to learned patch values. Class queries stay intact. Each
batch item changes only one head. Controls use the same batch shape since
changing batch shape alone shifted raw depth by up to .00651. The 3,456
interventions include both copies of the shadow. On distinct inputs, mean
correlation with unmodified depth was .982 for zero, .986 for uniform and
.990 for selected filters. Wave outputs can agree while both miss geometry.

## An interaction that single-head tests missed

Six heads selected the narrow Gaussian. IDs below are zero-based block.head.
At 45° illumination, replacing any one of them gave sphere r ≥ .979.
Of 64 subsets only two yielded negative r. The smaller comprised 2.3,
3.1, 3.4, 3.5 and 4.5 (−.149). Adding 1.1 gave −.223. At 225° all
subsets stayed positive. A plane fit explained 75.9% of the modified
45° output variance. Removing the plane left r = −.455, versus .998
for the unmodified detrended depth.

Across 16 azimuths spaced by 22.5° (right is 0°, down is 90°), the
unmodified network scored .949–.995. The six Gaussian replacements
produced negative correlations from 45° through 135° inclusive. Preserving
the original class-token mass and contribution yielded the same five
failures. Uniform aggregation yielded none. Replaying exact attention
through the intervention hooks reproduced the original depth exactly.

This establishes an interaction under intervention. It does not identify
a dedicated convexity circuit. Substitutions can also push later layers
outside their normal activation range. The six-head follow-up was chosen
after inspecting the first results. The sweep uses one shape and material.

![Subset and readout tests](looking-glass-probes.png)

## Is wave height still accessible?

At each of 3, 6 and 12 cycles, fit separate ridge regressions using four
quadrature phases and test four new phases shifted 45°. Targets are mean
height in 14² patches, excluding a two-patch border. Average feature
maps to the same grid. Use centered training features with penalty
0.001 times mean Gram diagonal. At six cycles the mean signed test
correlations were .976 for raw patch pixels, .990 for the last transformer
block, .970 after fusion, .421 after the penultimate ReLU and .004 for raw
depth. Mean absolute raw correlation was .049. This simple signal is
accessible before the final readout. Raw pixels do equally well, so the
test cannot establish a learned representation of height.

Reversing the horizontal light gives identical images to shifting phase by
π under the original light. The labels reverse exactly. Every tested linear
probe changed sign in the mean. A useful direction for Relief is to combine
local signed integration with evidence for illumination polarity, testing
the combined operator under relighting before accepting it.

## Reproduction

Use a compatible CUDA PyTorch environment with torchvision, NumPy, OpenCV
and Matplotlib. Set UPSTREAM to the checkout pinned above and WEIGHTS to
[the Small checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Small).
The scripts check SHA-256 against
`715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378`.
Set HEADS to the private flame-comfy-dns-1000-v2 directory or omit both
heads options. Use a fresh output directory. The snapshot takes about 1.8 GiB.

```sh
zig build comfy -Doptimize=ReleaseFast
export PYTHONPATH="$UPSTREAM"
LIB=zig-out/ComfyUI-Relief/librelief_comfy.so
OUT=zig-out/glass
D=bench/looking_glass
python3 "$D/probe.py" "$WEIGHTS" "$LIB" "$OUT" --snapshot --heads "$HEADS"
python3 "$D/group.py" "$WEIGHTS" "$OUT" --heads "$HEADS"
python3 "$D/readout.py" "$WEIGHTS" "$OUT/readout.csv"
python3 "$D/compare.py" "$OUT" "$LIB"
python3 "$D/check.py" "$OUT"
python3 "$D/plot.py" "$OUT"
```

Keep the weights, private renders and snapshots outside the repository.
The benchmark makes no changes to the shipping solver or ComfyUI workflows.
