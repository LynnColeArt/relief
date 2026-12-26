"""Summaries and offline explorer for the quadratic-phase sweep."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from chirp_trials import scene
from dense import OUT, write

ROOT = Path("bench/results")


def curvature(modes):
    """RMS of the two principal curvatures of the true graph, per pixel."""
    y, x = (np.indices((32, 32)) - 15.5) / 32
    p, q, xx, xy, yy = np.zeros((5, 32, 32))
    s = 2 * np.pi / 32
    for a, b, u, v, c, d, e in modes:
        phi = (
            2 * np.pi * (u * x + v * y + 0.5 * c * x * x + d * x * y + 0.5 * e * y * y)
        )
        z = a * np.cos(phi) + b * np.sin(phi)
        t = b * np.cos(phi) - a * np.sin(phi)
        kx = s * (u + c * x + d * y)
        ky = s * (v + d * x + e * y)
        p += kx * t
        q += ky * t
        xx += s * c * t / 32 - z * kx * kx
        xy += s * d * t / 32 - z * kx * ky
        yy += s * e * t / 32 - z * ky * ky
    norm = 1 + p * p + q * q
    trace = ((1 + q * q) * xx - 2 * p * q * xy + (1 + p * p) * yy) / norm**1.5
    determinant = (xx * yy - xy * xy) / norm**2
    return np.sqrt(np.mean(trace**2 - 2 * determinant) / 2)


def load():
    groups = defaultdict(lambda: defaultdict(list))
    for name in ("chirps", "chirp-scale", "chirp-directions"):
        with (ROOT / (name + ".csv")).open() as f:
            for r in csv.DictReader(f):
                key = (
                    r["method"],
                    r["family"],
                    int(r["strength"]),
                    float(r["sigma"]),
                    float(r.get("scale", 1)),
                )
                groups[key][int(r["trial"])].append(r)
    return groups


def describe(key, group):
    method, family, strength, sd, scale = key
    decisions = []
    curves = []
    shape = []
    for i, p in group.items():
        assert [int(r["n"]) for r in p] == list(range(21))
        assert len({int(r["site"]) for r in p[1:]}) == 20
        assert all(np.isfinite(float(r["r2"])) for r in p)
        curves.append([float(r["r2"]) >= 0.99 for r in p])
        decisions.append(next((r for r in p if int(r["ready"])), None))
        shape.append(curvature(scene(i, family, strength, sd, scale)[3]))
    hits = np.sum(curves, axis=0)
    total = len(group)

    def first(target):
        return next((i for i, h in enumerate(hits) if h >= target * total), None)

    stopped = [r for r in decisions if r]
    return {
        "method": method,
        "family": family,
        "strength": strength,
        "noise": sd,
        "scale": scale,
        "trials": total,
        "curvature": float(np.mean(shape)),
        "first95": first(0.95),
        "first_all": first(1),
        "stops": len(stopped),
        "passes": sum(float(r["r2"]) >= 0.99 for r in stopped),
        "withheld": sum(float(r["withheld"]) >= 0.99 for r in stopped),
        "mean_cost": sum(int(r["n"]) if r else 20 for r in decisions) / total,
        "max_cost": max(int(r["n"]) if r else 20 for r in decisions),
        "three": sum(int(r["found"]) == 3 for r in stopped),
        **{f"n{n}": int(h) for n, h in enumerate(hits)},
    }


def main():
    groups = load()
    results = [describe(k, g) for k, g in groups.items()]
    for method in ("scale", "stationary", "random"):
        for (m, f, s, sd, scale), g in list(groups.items()):
            if m == method:
                ref = groups["adaptive", f, s, sd, 1]
                key = method + "-reference", f, s, sd, 1
                if not any(
                    row["method"] == key[0] and row["strength"] == s for row in results
                ):
                    results.append(describe(key, {i: ref[i] for i in g}))
    OUT.mkdir(exist_ok=True)
    write("chirp-summary.csv", results)
    examples = json.loads((OUT / "chirp-examples.json").read_text())
    for ex in examples:
        p = groups["adaptive", "mixed", ex["strength"], ex["noise"], 1][0]
        np.testing.assert_allclose(ex["r2"], [float(r["r2"]) for r in p], atol=1e-8)
        assert ex["sites"] == [int(r["site"]) for r in p[1:]]
    html = Path(__file__).with_name("chirps.html").read_text()
    (OUT / "chirps.html").write_text(
        html.replace("__RESULTS__", json.dumps(results)).replace(
            "__EXAMPLES__", json.dumps(examples, separators=(",", ":"))
        )
    )


if __name__ == "__main__":
    main()
