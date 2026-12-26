"""Paired pose evaluation, resampling identities with all their views."""

import csv
import sys

import numpy as np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))


def report(group):
    def col(k):
        return np.array([float(row[k]) for row in group])

    ids, g = np.unique([r["key"].rsplit("-", 1)[0] for r in group], return_inverse=True)
    draws = np.random.default_rng(42).integers(len(ids), size=(10000, len(ids)))
    counts = np.bincount(g)[draws].sum(1)
    print(
        len(group),
        "views",
        len(ids),
        "identities",
        "exact before/after",
        sum(col("before")),
        sum(col("exact")),
        "swaps",
        sum(col("initial") != col("final")),
        "yaw hits",
        sum(col("yaw") == col("true_yaw")),
    )
    for suffix in ("", "_face", "_fine", "_all", "_error"):
        a, b, c = [col(k + suffix) for k in ("multi", "base", "pose")]
        if not np.isfinite([a, b, c]).all():
            raise ValueError(suffix)
        means = np.bincount(g, c - a)[draws].sum(1) / counts
        sign = -1 if suffix == "_error" else 1
        print(
            suffix or "overall",
            np.round(np.median([a, b, c], axis=1), 4),
            "wins vs old/base",
            sum(sign * (c - a) > 0),
            sum(sign * (c - b) > 0),
            "mean delta",
            round((c - a).mean(), 4),
            np.percentile(means, [2.5, 97.5]).round(4),
        )
    a, c = col("multi_face"), col("pose_face")
    print(
        "negative old/new, fixed, introduced",
        sum(a < 0),
        sum(c < 0),
        sum((a < 0) & (c >= 0)),
        sum((a >= 0) & (c < 0)),
    )
    for prefix in ("old_", ""):
        angle = np.degrees(np.arctan2(col(prefix + "ly"), col(prefix + "lx")))
        print(
            "median absolute azimuth error",
            np.median(abs((angle + 135 + 180) % 360 - 180)),
        )


report(rows)
report([r for r in rows if float(r["true_yaw"]) == -30])
for view in sorted({r["key"][-3:] for r in rows}):
    a, b = np.array(
        [
            [float(r[k + "_face"]) for r in rows if r["key"].endswith(view)]
            for k in ["multi", "pose"]
        ]
    )
    print(view, len(a), np.round(np.median([a, b], axis=1), 3), sum(b > a))

rotated = [r for r in rows if float(r["true_yaw"]) == -30]
for group in (rows, rotated):
    print(
        "Median correction correlation",
        np.median([float(r["correction_r"]) for r in group]),
    )
angles = [0, 90, 180, 270]


def sweep(k):
    return np.array([[float(r[k + str(a)]) for r in rotated] for a in angles])


a, b, c = [sweep(k) for k in ("multi", "base", "pose")]
print(
    "Relit medians",
    np.median([a, b, c], axis=(1, 2)),
    "wins",
    np.sum(c > a),
    np.sum(c > b),
    "negative",
    np.sum(c < 0),
)
print("Relit by angle", np.median([a, b, c], axis=2))
print(
    "Azimuth error",
    np.unique(
        np.abs((sweep("azimuth") - np.array(angles)[:, None] + 180) % 360 - 180).round(
            1
        ),
        return_counts=True,
    ),
)
