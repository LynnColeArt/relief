"""Validate paired trajectories and generate the offline atlas."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from dense import OUT, write

ROOT = Path("bench/results/adaptive")
METHODS = ("adaptive", "random", "winding")


def read(name):
    with (ROOT / f"adaptive{name}.csv").open() as file:
        for r in csv.DictReader(file):
            yield (
                float(r["sigma"]),
                r.get("method", "adaptive"),
                int(r["trial"]),
                int(r["count"]),
                r,
            )


def holdout():
    groups = defaultdict(list)
    for sd, _, i, n, r in read("-holdout"):
        assert 1000 <= i < 1050
        groups[sd, n].append(r)
    rows = []
    for (sd, n), trial in sorted(groups.items()):
        assert len(trial) == 50
        row = {
            "sigma": sd,
            "count": n,
            "passes": sum(float(r["r2"]) >= 0.99 for r in trial),
        }
        if trial[0]["expanded"]:
            row["winding"] = sum(float(r["winding"]) >= 0.99 for r in trial)
            row["expanded"] = sum(float(r["expanded"]) >= 0.99 for r in trial)
        rows.append(row)
    write("holdout-summary.csv", rows)


def main():
    data = defaultdict(dict)
    for suffix in ("", "-expand", "-control"):
        for sd, m, i, n, r in read(suffix):
            key = sd, m, suffix
            assert (i, n) not in data[key] and np.isfinite(float(r["r2"]))
            data[key][i, n] = r
    results = []
    atlas = []
    for sd in sorted({k[0] for k in data}):
        panel = {"sigma": sd, "paths": [], "curves": []}
        for m in METHODS:
            raw = data[sd, m, ""]
            assert len(raw) == 1700
            paths = [[int(raw[i, n]["site"]) for n in range(1, 17)] for i in range(100)]
            assert all(
                len(set(p)) == 16 and min(p) >= 0 and max(p) < 1024 for p in paths
            )
            panel["paths"].append(paths)
            for suffix in ("", "-expand", "-control"):
                group = data.get((sd, m, suffix))
                if group is None:
                    continue
                expanded = suffix == "-expand"
                counts = range(7, 13) if expanded else range(17)
                trials = range(30 if suffix == "-control" else 100)
                assert len(group) == len(counts) * len(trials)
                hits = [
                    sum(float(group[i, n]["r2"]) >= 0.99 for i in trials)
                    for n in counts
                ]
                row = {
                    "sigma": sd,
                    "method": m + suffix,
                    "trials": len(trials),
                    "first_all": next(
                        (
                            n
                            for n, h in zip(counts, hits, strict=True)
                            if h == len(trials)
                        ),
                        None,
                    ),
                    **{f"n{n}": h for n, h in zip(counts, hits, strict=True)},
                }
                if not expanded:
                    stops = [
                        next(
                            (n for n in counts if float(group[i, n]["risk"]) <= 0.0025),
                            None,
                        )
                        for i in trials
                    ]
                    decided = [(i, n) for i, n in enumerate(stops) if n is not None]
                    row.update(
                        stops=len(decided),
                        correct=sum(float(group[k]["r2"]) >= 0.99 for k in decided),
                        mean_cost=np.mean([16 if n is None else n for n in stops]),
                    )
                results.append(row)
                if suffix != "-control":
                    panel["curves"].append(row)
        atlas.append(panel)
    OUT.mkdir(exist_ok=True)
    holdout()
    write("adaptive-summary.csv", results)
    html = Path(__file__).with_name("adaptive.html").read_text()
    (OUT / "adaptive.html").write_text(
        html.replace("__DATA__", json.dumps(atlas, separators=(",", ":")))
    )


if __name__ == "__main__":
    main()
