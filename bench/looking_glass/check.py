"""Audit result coverage and separate fitted tilt from sphere curvature."""

import csv
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])


def rows(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


scores = rows("scores")
assert len(scores) in (17, 20)
assert all(
    float(r["trace_max"]) == 0 and float(r["attention_max"]) < 1e-4 for r in scores
)
for name in ("sphere", "relit"):
    subset = {
        int(r["bits"]): float(r["truth_r"])
        for r in rows("subsets")
        if r["case"] == name
    }
    assert set(subset) == set(range(64))
    data = np.load(root / (name + ".npz"))
    mask = data["mask"]
    y, x = np.nonzero(mask)
    design = np.column_stack((x, y, np.ones_like(x)))
    for bits, z in [(0, data["network"]), (63, np.load(root / (name + "_local.npy")))]:
        a = z[mask]
        t = data["truth"][mask]
        residual = a - design @ np.linalg.lstsq(design, a, rcond=None)[0]
        np.testing.assert_allclose(np.corrcoef(t, a)[0, 1], subset[bits], atol=1e-5)
        print(
            name,
            bits,
            "tilt fraction",
            1 - residual.var() / a.var(),
            "detrended r",
            np.corrcoef(t, residual)[0, 1],
        )
for name in ("affinity", "interventions"):
    entries = rows(name)
    assert len(entries) == len(
        {(r["case"], r["block"], r["head"], r.get("mode")) for r in entries}
    )
    assert (
        len(entries)
        == (len(scores) if name == "affinity" else 3 * (len(scores) - 4)) * 72
    )
assert all(float(r["rmse"]) == 0 for r in rows("group") if r["mode"] == "replay")
for mode in ("local", "keep_cls", "zero", "uniform", "replay"):
    sweep = [
        float(r["truth_r"])
        for r in rows("group")
        if r["mode"] == mode and r["case"].startswith("light_")
    ]
    assert len(sweep) == 16
    print(mode, "negative", sum(r < 0 for r in sweep), "range", min(sweep), max(sweep))
for r in rows("readout"):
    np.testing.assert_allclose(
        float(r["same_light"]), -float(r["opposite_light"]), atol=1e-5
    )
