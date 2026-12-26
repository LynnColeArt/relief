"""Summarize paired differences with whole identities as bootstrap units."""

import csv
import sys

import numpy as np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
ids, group = np.unique([r["key"].rsplit("-", 1)[0] for r in rows], return_inverse=True)
draws = np.random.default_rng(42).integers(len(ids), size=(10000, len(ids)))
counts = np.bincount(group)[draws].sum(axis=1)


def col(name):
    return np.array([float(r[name] or "nan") for r in rows])


print(len(rows), "views", len(ids), "identities")
for metric in ["", "_legacy", "_all", "_face", "_fine", "_error"]:
    new = col("multi" + metric)
    print(metric or "global", "median", np.median(new))
    for mode in ["joint", "blur", "single", "fixed"]:
        base = col(mode + metric)
        delta = new - base
        if not np.isfinite(delta).all():
            raise ValueError(f"Nonfinite {mode}{metric}")
        means = np.bincount(group, delta)[draws].sum(axis=1) / counts
        wins = np.sum(delta < 0 if metric == "_error" else delta > 0)
        print(
            mode, np.median(base), wins, delta.mean(), np.percentile(means, [2.5, 97.5])
        )

if "angle0" in rows[0]:
    frontal = np.array([r["key"].endswith("v00") for r in rows])
    angles = np.arange(0, 360, 90)

    def sweep(name):
        return np.array([col(name + str(a))[frontal] for a in angles])

    err = np.abs((sweep("angle") - angles[:, None] + 180) % 360 - 180)
    fixed = sweep("fixed")
    auto = sweep("detail")
    print("Azimuth errors", np.unique(err.round(1), return_counts=True))
    print(
        "Relit medians", np.median(fixed), np.median(auto), "wins", np.sum(auto > fixed)
    )

for view in sorted({r["key"].rsplit("-", 1)[1] for r in rows}):
    selected = np.array([r["key"].endswith(view) for r in rows])
    scores = col("multi_face")[selected]
    print(view, len(scores), "median", np.median(scores), "negative", np.sum(scores < 0))
