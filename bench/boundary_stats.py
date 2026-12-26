"""Paired mean differences, resampling entire head identities or reference images."""

import argparse
import csv
from pathlib import Path

import numpy as np


def summarize(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for key in rows[0]:
        if not key.startswith("base_"):
            continue
        metric = key[5:]
        groups = {}
        for r in rows:
            if not r[key]:
                continue
            unit = r["id"] if "id" in r else r["key"].rsplit("-", 1)[0]
            groups.setdefault(unit, []).append(
                [float(r[p + metric]) for p in ("base_", "weak_", "new_")]
            )
        if not groups:
            continue
        values = np.concatenate(list(groups.values()))
        if not np.isfinite(values).all():
            raise ValueError(metric)
        counts = np.array([len(v) for v in groups.values()])
        # Multiplicities give unequal-size clusters their original view weight.
        weights = np.random.default_rng(42).multinomial(
            len(groups), np.full(len(groups), 1 / len(groups)), size=10000
        )
        sums = np.array([np.sum(v, axis=0) for v in groups.values()])
        means = weights @ sums / (weights @ counts)[:, None]
        result = {
            "dataset": path.stem,
            "metric": metric,
            "n": len(values),
            "clusters": len(groups),
        }
        for i, model in enumerate(("base", "weak", "transport")):
            result[model] = values[:, i].mean()
        for i, model in enumerate(("base", "weak")):
            delta = values[:, 2] - values[:, i]
            low, high = np.percentile(means[:, 2] - means[:, i], [2.5, 97.5])
            result.update(
                {
                    model + "_" + k: v
                    for k, v in zip(
                        ("delta", "low", "high", "up", "down"),
                        (delta.mean(), low, high, (delta > 0).sum(), (delta < 0).sum()),
                    )
                }
            )
        yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    stats = [
        r for name in ("refs", "heads") for r in summarize(folder / (name + ".csv"))
    ]
    with (folder / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)
