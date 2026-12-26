"""Summarize fixed budgets and stopping separately. Replay selected trials for the atlas."""

import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from dense import OUT, write
from local_trials import scene
from localized import run


def summarize():
    groups = defaultdict(lambda: defaultdict(list))
    for name in ("packets", "packet-local"):
        with Path(f"bench/results/{name}.csv").open() as f:
            for r in csv.DictReader(f):
                trial = int(r["trial"])
                key = (
                    r["method"],
                    r["kind"],
                    float(r["sigma"]),
                    float(r["radius"]),
                    trial // 1000,
                )
                groups[key][trial].append(r)
    for (method, kind, noise, radius, fresh), trials in groups.items():
        paths = list(trials.values())
        for p in paths:
            assert [int(r["n"]) for r in p] == list(range(21))
            sites = {int(r["site"]) for r in p[1:]}
            assert len(sites) == 20 and min(sites) >= 0 and max(sites) < 1024

        def passes(k, paths=paths):
            return np.array([[float(r[k]) >= 0.99 for r in p] for p in paths])

        tile = passes("r2")
        both = tile & passes("local")
        stops = np.array(
            [next((i for i, r in enumerate(p) if int(r["ready"])), 21) for p in paths]
        )

        def first(a, threshold=1.0):
            return next((i for i, v in enumerate(a.mean(0)) if v >= threshold), None)

        yield dict(
            method=method,
            kind=kind,
            noise=noise,
            radius=radius,
            fresh=fresh,
            trials=len(paths),
            tile0=int(tile[:, 0].sum()),
            first_tile=first(tile),
            first_all=first(both),
            first95=first(both, 0.95),
            stops=int(sum(stops <= 20)),
            passes=int(
                sum((stops <= 20) & both[np.arange(len(paths)), stops.clip(max=20)])
            ),
            mean_cost=float(stops.clip(max=20).mean()),
            paired15=int(both[:15, -1].sum()),
            single_misses=sum(
                int(p[-1]["found"]) == 1 and not ok
                for p, ok in zip(paths, both[:, -1], strict=True)
            ),
            **{f"n{i}": int(v) for i, v in enumerate(both.sum(0))},
        )


def example(row):
    radius, noise = row["radius"], row["noise"]
    z, im, d, feature, roi, m = scene(1009 if row["fresh"] else 0, radius, noise)
    path = list(
        run(im, noise, d.__getitem__, trace=True, local=row["method"] == "local")
    )
    fields = np.stack([p[0] for p in path])
    fields -= fields.mean(1, keepdims=True)
    z -= z.mean()
    error = fields - z
    return {
        "radius": radius,
        "noise": noise,
        "method": row["method"],
        "center": m[0, 7:9].tolist(),
        "image": im.ravel().round(5).tolist(),
        "truth": z.round(5).tolist(),
        "fits": fields.round(5).tolist(),
        "sites": [int(p[-1]) for p in path[1:]],
        "r2": (1 - error.var(1) / z.var()).tolist(),
        "local": (1 - (error[:, roi] ** 2).sum(1) / (feature[roi] ** 2).sum()).tolist(),
    }


if __name__ == "__main__":
    rows = list(summarize())
    write("packet-summary.csv", rows)
    series = [
        r
        for r in rows
        if (not r["fresh"] or r["method"] == "holdout")
        and r["method"] in ("adaptive", "local", "holdout")
        and r["kind"] == "transverse"
    ]
    with ProcessPoolExecutor(6) as pool:
        examples = list(pool.map(example, series))
    html = Path(__file__).with_name("localized.html").read_text()
    (OUT / "localized.html").write_text(
        html.replace("__RESULTS__", json.dumps(series)).replace(
            "__EXAMPLES__", json.dumps(examples, allow_nan=False)
        )
    )
