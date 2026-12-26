"""Replay image discovery before auditing a stopped model with depth."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from adaptive import SD, L, N
from dense import OUT, render, write
from discovery import recover
from discovery_trials import fixture
from expand import dictionary

ROOT = Path("bench/results")


def scene(key):
    i, sd, u, v = key
    z, p, q, truth = fixture(i, 4, (u, v)) if u else fixture(i, 3)
    image = render(p, q, L) + np.random.default_rng(311000 + i).normal(0, sd, z.shape)
    values = z.ravel() + np.random.default_rng(155000 + i).normal(0, SD, N)
    return z.ravel(), truth, image, values


def replay(key):
    z, _, image, values = scene(key)
    sites = []

    def read(i):
        sites.append(i)
        return values[i]

    modes, _, path, stop = recover(image, key[1], read)
    assert stop == len(sites)
    freq, b, *_ = dictionary()
    seed = (b[[freq.index(m) for m in modes]].reshape(-1, N) @ path[-1][0]) * 2 / N
    return {
        "seed": seed.tolist(),
        "key": key,
        "modes": modes,
        "sites": sites,
        "baseline": 1 - (path[-1][0] - z).var() / z.var(),
    }


def inputs():
    with (ROOT / "discovery-transfer.csv").open() as f:
        old = {
            (int(r["trial"]), float(r["sigma"]), int(r["u"]), int(r["v"])): r
            for r in csv.DictReader(f)
        }
    jobs = list(old)
    jobs.extend((i, 0.03, 0, 0) for i in range(30))
    jobs.extend(
        (i, 0.03, u, v)
        for u, v in sorted({k[2:] for k in old})
        for start in (4000, 5000)
        for i in range(start, start + 20)
    )
    return jobs, old


def cache_paths():
    jobs, old = inputs()
    with ProcessPoolExecutor(5) as pool:
        paths = list(pool.map(replay, jobs))
    for r in paths:
        if r["key"] in old:
            orig = old[r["key"]]
            assert (
                int(orig["depths"]) == len(r["sites"])
                and str(r["modes"]) == orig["modes"]
            )
            np.testing.assert_allclose(
                r["baseline"], float(orig["r2"]), atol=1e-9, rtol=1e-8
            )
    (OUT / "depth-paths.json").write_text(json.dumps(paths))


def evaluate(record):
    from depth_discovery import audit

    i, sd, u, v = record["key"]
    z, truth, image, values = scene(record["key"])
    initial = {j: values[j] for j in record["sites"]}
    base = {
        "trial": i,
        "sigma": sd,
        "u": u,
        "v": v,
        "prior": len(initial),
        "baseline": record["baseline"],
    }
    if not initial:
        return [{**base, "method": "no_depth", "added": 0, "r2": record["baseline"]}]
    random = np.random.default_rng(511000 + i).permutation(N)
    random = [j for j in random if j not in initial]
    rows = []
    modes = {tuple(m) for m in record["modes"]}
    for method, order in (("adaptive", None), ("random", random)):
        path = audit(
            image,
            sd,
            record["modes"],
            record["seed"],
            initial,
            values.__getitem__,
            trace=True,
            budget=5,
            order=order,
        )
        for n, (field, freq, prob, site, ready) in enumerate(path):
            support = modes if freq is None else modes | {freq}
            rows.append(
                {
                    **base,
                    "method": method,
                    "added": n,
                    "site": site if n else -1,
                    "winner": str(freq),
                    "confidence": prob,
                    "ready": int(ready),
                    "exact": int(support == set(truth)),
                    "r2": 1 - (field - z).var() / z.var(),
                }
            )
    return rows


def run(paths):
    records = json.loads(paths.read_text())
    with ProcessPoolExecutor(4) as pool:
        write(
            "depth-audit.csv",
            [row for rows in pool.map(evaluate, records) for row in rows],
        )


if __name__ == "__main__":
    cache_paths()
    run(OUT / "depth-paths.json")
