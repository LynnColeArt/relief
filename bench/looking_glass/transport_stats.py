"""Audit projected-value probes and summarize per-image interventions."""

import csv
import sys
from pathlib import Path

import numpy as np

HEADS = ["1.1", "2.3", "3.1", "3.4", "3.5", "4.5"]
SIDES = ["left", "right", "top", "bottom", "right", "left"]
BACK = ["right", "left", "bottom", "top", "left", "right"]


def read(root, name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def paired(rows, label, groups):
    by_key = {(r["case"], r[label]): r for r in rows}
    cases = sorted({key for key, _ in by_key})
    assert len(rows) == len(by_key) == len(cases) * len(groups)
    return {key: [by_key[c, key] for c in cases] for key in groups}


def col(rows, name):
    a = np.array([float(r[name]) for r in rows])
    if not np.isfinite(a).all():
        raise ValueError(name)
    return a


def analyze(root):
    modes = [
        "native",
        "shift",
        "center",
        "even",
        "first",
        "image_odd",
        "image_delta",
        "image_full",
    ]
    causal = paired(read(root, "causal"), "mode", modes)
    energy = paired(read(root, "energy"), "head", HEADS)
    sensitivity = paired(read(root, "sensitivity"), "head", HEADS)

    def filt(data, name):
        return [r for r in data if r["case"].startswith(name + "_")]

    print(
        "Mode, mean depth correlation for three analytic shapes, p05 and median agreement for reference crops"
    )
    for mode, rows in causal.items():
        assert len(rows) == 237
        shape = [
            col(filt(rows, key), "truth_r") for key in ("light", "ellipse", "bumpy")
        ]
        assert all(len(s) == 16 for s in shape)
        print(
            mode,
            np.round(np.mean(shape, axis=1), 4),
            np.percentile(col(filt(rows, "ref"), "output_r"), [5, 50]).round(4),
        )
    strips = paired(read(root, "strips"), "side", ["near", "far"])
    for side, rows in strips.items():
        sub = filt(rows, "ref")
        estimates = []
        for h in HEADS:
            samples = filt(energy[h], "ref")
            assert [a["case"] for a in samples] == [a["case"] for a in sub]
            estimates.append(1 - col(sub, h).sum() / col(samples, "odd").sum())
        print(
            side,
            "strip energy explained",
            np.round(estimates, 4),
            "median output agreement",
            np.median(col(sub, "output_r")),
        )
        print(
            side,
            "analytic means",
            [
                round(col(filt(rows, k), "truth_r").mean(), 4)
                for k in ("light", "ellipse", "bumpy")
            ],
        )
    print(
        "near beats far on output",
        sum(
            col(filt(strips["near"], "ref"), "output_r")
            > col(filt(strips["far"], "ref"), "output_r")
        ),
    )
    edges = paired(read(root, "edges"), "edge", ["facing", "opposite"])
    f, b = [filt(r, "ref") for r in edges.values()]
    assert len(f) == 189
    print(
        "Head, fraction of squared odd signal explained by mean, moments, pixels, contrast and RGB. Then sensitivity inside patch, facing and opposite. Last, median paired projected RMS ratio and wins."
    )
    for key, near, far in zip(HEADS, SIDES, BACK, strict=True):
        samples = filt(energy[key], "ref")
        assert [a["case"] for a in samples] == [a["case"] for a in f]
        power = col(samples, "odd").sum()
        explained = [
            1 - col(samples, k).sum() / power
            for k in ("mean", "moments", "pixels", "contrast", "rgb")
        ]
        s = sensitivity[key]
        assert len(s) == 32
        masses = [col(s, k).mean() for k in ("inside", near, far)]
        ratio = col(f, key) / col(b, key)
        print(
            key,
            np.round(explained, 3),
            np.round(masses, 3),
            round(np.median(ratio), 3),
            sum(ratio > 1),
        )
    ratio = col(f, "rmse") / col(b, "rmse")
    print(
        "Output RMSE ratio, quartiles and wins",
        np.percentile(ratio, [25, 50, 75]).round(3),
        sum(ratio > 1),
    )
    print(
        "Median output r", np.median(col(f, "output_r")), np.median(col(b, "output_r"))
    )
    for side, rows in edges.items():
        r = col(filt(rows, "light"), "truth_r")
        print("sphere", side, r.mean(), sum(r < 0))


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
