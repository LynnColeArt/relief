"""Paired estimates with percentile intervals resampling entire identities."""

import csv
import sys
from pathlib import Path

import numpy as np


def summarize(rows):
    ids, group = np.unique(
        [r["key"].rsplit("-", 1)[0] for r in rows], return_inverse=True
    )
    draws = np.random.default_rng(42).integers(len(ids), size=(10000, len(ids)))
    sizes = np.bincount(group)[draws].sum(axis=1)

    def col(name):
        return np.array([float(r[name]) for r in rows])

    signal = col("signal")
    failed = col("base_error") >= signal
    for model in ("base", "mask", "paint", "both"):
        bad = col(model + "_error") >= signal
        result = {
            "model": model,
            "ids": len(ids),
            "views": len(rows),
            "failed": bad.sum(),
            "fixed": (failed & ~bad).sum(),
            "new": (bad & ~failed).sum(),
            "detected": (col(model + "_amplitude") > 0).sum(),
        }
        for field in ("fine", "error", "global", "iou", "failure"):
            x, b = (
                (bad, failed)
                if field == "failure"
                else (col(model + "_" + field), col("base_" + field))
            )
            delta = x.astype(float) - b
            if field == "fine":
                result.update(improved=(delta > 0).sum(), worse=(delta < 0).sum())
            samples = np.bincount(group, weights=delta)[draws].sum(axis=1) / sizes
            lo, hi = np.quantile(samples, [0.025, 0.975])
            for k, v in zip(
                ("", "_delta", "_lo", "_hi"), (x.mean(), delta.mean(), lo, hi)
            ):
                result[field + k] = round(v, 6)
        yield result


if __name__ == "__main__":
    writer = None
    for filename in sys.argv[1:]:
        path = Path(filename)
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        groups = {"all": rows}
        if any(r["painted"] == "1" for r in rows):
            for p in ("0", "1"):
                groups[p] = [r for r in rows if r["painted"] == p]
        for subset, data in groups.items():
            for row in summarize(data):
                result = dict(dataset=path.stem, painted=subset, **row)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(result))
                    writer.writeheader()
                writer.writerow(result)
