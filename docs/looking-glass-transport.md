# Looking Glass III · what crosses a patch boundary?

[Study II](looking-glass-directions.md) found six attention heads that
could read a fixed neighbor while retaining much of the model's output.
Here we ask which pixels affect those values and how well a classical
patch descriptor predicts the information that depends on direction.

![Projected value sensitivities and finite perturbations](looking-glass-transport.png)

## Definitions

Keep the original checkpoint, 518² input and six frozen offsets δ from
study II. For each head let V denote its learned value at the current
layer. All spatial differences below operate on these 64 channels.
Write V+ and V− for reads at p ± δ with replicated boundaries.

    D = (V+ − V−) / 2
    E = (V+ + V−) / 2
    V+ = V + D + (E − V)

D is a signed first difference. E − V is half a second difference.
W is the head's slice of the output projection followed by LayerScale.
Bias cancels in the difference. We measure squared projected energy as
the sum over tokens of Dᵀ Wᵀ W D, before mixing across heads or blocks.

Use every third reference in numeric gallery order starting at index
zero for fitting (95 crops), leaving 189 for evaluation. These crops
were previously examined in study II. This split does not ensure
independence of subjects, sources or scenes. Analytic tests use the same
three shapes and 16 light directions per shape as study II.

## Decomposing the fixed read

Replace only the six heads' patch outputs. Class queries and all other
heads stay active. A hat denotes a value predicted from image data.
Scores for analytic shapes are mean signed correlations with true depth.
Reference scores are 5th percentile and median correlation with the
original network, with no independent scene depth.

| Read | Sphere | Ellipsoid | Rippled dome | Reference p05 | Reference median |
|---|---:|---:|---:|---:|---:|
| Original | .978 | .854 | .951 | 1 | 1 |
| V+ | .975 | .872 | .963 | .973 | .999 |
| V | −.401 | .210 | −.241 | −.659 | .161 |
| E | .472 | .654 | .857 | .553 | .980 |
| V + D | .943 | .909 | .891 | −.031 | .855 |
| E + D̂ | .687 | .669 | .957 | .867 | .992 |
| V + (V̂+ − V̂) | .359 | .638 | .719 | −.467 | .706 |
| V̂+ | .357 | .502 | .328 | .022 | .903 |

First differences help the sphere considerably. Dropping second differences
is unreliable on the photographs. The simple predictor can recover part
of the signed term when the learned symmetric contribution stays in place.
It cannot replace the whole value field reliably.

## Linear prediction

Fit ridge regression from the current source patch to each head's native
V. Accumulate normal equations in float64 over all training patches. Use
an unpenalized intercept and λ = .001 times mean centered Gram diagonal.
The full contrast descriptor contains sRGB luma mean, population standard
deviation, centered luma divided by (.04 + standard deviation), and five
normalized spatial moments (x, y, xy, x², y²). The strip versions only
use the 42 pixels along one side, with their own mean and deviation and
no spatial moments. Each head uses its preferred side consistently for
both terms of D̂. Fitting uses neither true depth nor evaluation images.

Report 1 − Σ‖W(D − D̂)‖² / Σ‖WD‖² on 189 crops, pooling all tokens and
images within each head. This measures the signed term's squared energy
explained relative to zero. It is not a fraction of depth recovered.

| Block.head | Reads | Mean only | Full contrast | Facing 3 px | Opposite 3 px |
|---|---|---:|---:|---:|---:|
| 1.1 | right | .151 | .673 | .626 | .092 |
| 2.3 | left | .049 | .294 | .233 | .080 |
| 3.1 | down | .050 | .188 | .166 | .044 |
| 3.4 | up | .043 | .159 | .134 | .044 |
| 3.5 | left | .015 | .054 | .033 | .018 |
| 4.5 | right | .015 | .050 | .034 | .017 |

The facing-strip approximation of E + D̂ gave median output agreement
.99049 versus .98903 for the opposite strip and won 152/189 comparisons.
Both still use E from the network. The strip comparison was chosen after
inspecting sensitivity and is exploratory.

## Two checks on the edge effect

1. Differentiate W V at the center token with respect to input sRGB.
   Estimate per-pixel squared Jacobian norm with eight random sign
   projections (seed 42). Normalize each map by whole-image energy, then
   average over every sixth evaluation crop starting at zero (32 total).
   The heat maps use separate display ranges. Head 1.1 puts 81.8% of
   sensitivity on the leftmost three columns and 2.1% on the rightmost.
   The last head puts 23.0% and 7.3% on the corresponding sides.
2. Add mirrored RGB Gaussian noise of standard deviation .04 on the
   three facing or opposite rows or columns of every patch, without
   clipping. Measure the resulting native value changes in separate
   passes. Inject these differences into only the six patch value
   projections during a clean forward pass. Keys, queries and class
   values receive no direct injection. Downstream changes propagate.
   Zero injection replays exactly. This is a joint intervention and
   can include overlapping effects from successive layers.

Each projected value changed more under facing noise in all 189 paired
comparisons. For depth, 182/189 changed more. The median paired ratio of
depth RMSE relative to the clean network was 2.234 (quartiles 1.698 and
2.985). Median output correlations were still very high (.9982 facing,
.9996 opposite). On the sphere mean geometric correlation was .855 facing
and .982 opposite with one noise draw per light. These tests characterize
this model under specific perturbations. They establish neither a semantic
role for a head nor a general solution to shape from shading.

## Reproduction

Use the environment and private gallery from [study II](looking-glass-directions.md).
The first command creates OUT. Avoid publishing imagery or fitted weights.
No change to the production solver is required.

```sh
D=bench/looking_glass
export PYTHONPATH="$UPSTREAM"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$D/test_transport.py"
python3 "$D/transport.py" "$WEIGHTS" "$GALLERY" "$OUT"
python3 "$D/sensitivity.py" "$WEIGHTS" "$GALLERY" "$OUT"
python3 "$D/edges.py" "$WEIGHTS" "$GALLERY" "$OUT"
python3 "$D/strips.py" "$WEIGHTS" "$GALLERY" "$OUT"
python3 "$D/transport_stats.py" "$OUT"
python3 "$D/transport_plot.py" "$OUT"
```
