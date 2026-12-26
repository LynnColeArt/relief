# Reopening image hypotheses with depth

**41 of the 55 failures were recoverable from the depths already collected.**
On the [original frequency sweep](discovery.md), a fixed budget of one
extra adaptive depth repaired 51 and two repaired all 55. Each case began
with four or five depths. No failure labels enter the estimator.

![Fixed additional measurement budgets](depth-audit.png)

## Fixed budgets and decisions

Each count is the number of previously failed trials with whole-tile
height R² ≥ 0.99 at the specified budget. We subtract only a constant
offset. Budgets are evaluated separately. Recovery need not be monotone.

| Failed subset | Reuse only | +1 | +2 | +3 |
|---|---:|---:|---:|---:|
| Original, adaptive | 41/55 | 51/55 | 55/55 | 55/55 |
| Original, random | 41/55 | 48/55 | 54/55 | 55/55 |
| Fresh, adaptive | 75/100 | 93/100 | 97/100 | 100/100 |
| Fresh, random | 75/100 | 87/100 | 97/100 | 98/100 |

The **default policy** accepts an extra wave at model weight ≥ 0.95 or
the existing support at ≥ 0.995. Otherwise it measures again and returns
the leading fit at two extra readings even if neither threshold is met.
These thresholds were chosen after examining the original sweep. They
are heuristic model weights, not calibrated probabilities of 99% recovery.

Among the original 55 failures it stopped immediately on 30, after one
query on 20 and after two on five. All passed, including one decision
at the budget limit below threshold. Mean final R² was 99.717%, worst
99.031%. The 30 additional readings on the failed subset are **not** the
cost of auditing the entire sweep. The other 65 cases consumed 113 more.
Only 19 of those 65 reached the weight threshold. All stayed above 99%.

The **challenge policy** requires an addition with weight ≥ 0.95, allows
up to three extra readings and otherwise keeps the original reconstruction.
It never stops early on a vote for the current model. This policy was
introduced after inspecting three misses on the first fresh batch.
We then generated the final batch with both policies fixed.

| Batch at σ = 0.03 | Original passes | Default passes | Extra depths | Challenge passes | Extra depths |
|---|---:|---:|---:|---:|---:|
| 3000–3019, development | 65/120 | 120/120 | 143 | 120/120 | 226 |
| 4000–4019, first fresh batch | 70/120 | 117/120 | 162 | 120/120 | 253 |
| 5000–5019, final validation | 70/120 | 120/120 | 142 | 120/120 | 229 |

Every batch uses the same six choices of fourth frequency. Phase and
sensor draws are paired across frequencies and methods within each trial.
The chart pools the two fresh batches. The stricter policy spent all
three readings on every already-correct case. On the three-wave control
both policies preserved all 30 passes. The 120 original low-noise trials
had stopped without depth, so the depth audit left them unchanged.

There is no claim of a universal minimum. In particular, assigning three
extra readings to every case and always returning the leading fit spoiled
one original pass. The challenge policy rejected that weak addition.

## How a depth can reveal a missing wave

The [research driver](../bench/reconstruction/depth_discovery.py) receives
the stopped surface, its frequencies, a dictionary of site-to-depth
measurements and a callback for new measurements. It retains the existing
frequencies and compares them to every single unused sinusoid in the
457-frequency dictionary. The count of true components is unknown. This
is one addition per audit. It does not search deletions or multiple
simultaneous additions.

Refit the incumbent image model starting from the stopped field, then
freeze its shading Jacobian. Stack the linearized image and depth rows,
dividing each by its sensor standard deviation. Center only depth rows
to eliminate the common height offset. For incumbent columns X, proposed
cosine and sine columns Y, and target t, form the residual projection
P = I − X(XᵀX)⁻¹Xᵀ implicitly. The conditional information and score are

    G = Yᵀ P Y
    h = Yᵀ P t.

For a zero-mean isotropic Gaussian prior with variance v = 0.1² on
each new coefficient, the [Zig kernel](../src/solver/design.zig) computes

    C = (G + I/v)⁻¹
    m = C h
    log BF = (hᵀm − log det(I + v G)) / 2.

The null receives half the prior mass. The remaining half is split
uniformly over additions. Refit the incumbent coefficients conditionally
on each proposed pair. Use the highest weight field for reconstruction
and the top 32 predictive distributions for the next point. The existing
Zig selector maximizes within-model variance plus between-model
disagreement, excluding every measured site. All candidates are rescored
after each answer. The local linearization, dictionary and sensor model
are assumptions. This is a calibrated, periodic 32 × 32 experiment with
depth noise σ = 0.005, not a general photograph benchmark.

## Reproduce

From the repository root with Zig 0.16, NumPy and Matplotlib on Linux,
generate the chart and summary from the [archived acquisition traces](../bench/results/depth-audit.csv)
using the report command. Run all commands to regenerate the simulation
and check live stopping decisions.

```sh
zig build test
zig build install-design -Doptimize=ReleaseFast
export OPENBLAS_NUM_THREADS=1
python3 -s bench/reconstruction/depth_trials.py
MPLBACKEND=Agg python3 -s bench/reconstruction/depth_report.py
python3 -s bench/reconstruction/verify_depth.py
```

The simulator checks the original 240 depth counts, mode sets and scores
before auditing. The report reads archived traces, while the verifier
uses regenerated paths. It compares live decisions against both reported
policies, checks common-offset invariance and compares projected evidence
against independent QR and augmented least-squares solves.
