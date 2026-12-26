"""Paired mean changes and percentile intervals resampling entire identities."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(path):
    methods = defaultdict(lambda: defaultdict(list))
    with path.open() as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            if method.startswith("random"):
                method = "random" + method[7:]
            methods[method][row["key"]].append(
                [
                    float(row[key])
                    for key in ("rmse", "shape", "fine", "detail", "failed")
                ]
            )
    keys = sorted(methods["base"])
    ids, group = np.unique([k.rsplit("-", 1)[0] for k in keys], return_inverse=True)
    draws = np.random.default_rng(42).integers(len(ids), size=(10000, len(ids)))
    sizes = np.bincount(group)[draws].sum(axis=1)

    def interval(x):
        samples = np.bincount(group, weights=x)[draws].sum(axis=1) / sizes
        return np.quantile(samples, [0.025, 0.975])

    data = {
        k: np.array([np.mean(m[key], axis=0) for key in keys])
        for k, m in methods.items()
    }
    for method, values in data.items():
        delta = values - data["base"]
        row = {
            "dataset": path.stem,
            "method": method,
            "views": len(keys),
            "ids": len(ids),
            "better": sum(delta[:, 0] < 0),
            "failures": sum(values[:, 4]),
        }
        for i, k in enumerate(("rmse", "shape", "fine", "detail")):
            row[k] = values[:, i].mean()
            row[k + "_delta"] = delta[:, i].mean()
            row[k + "_lo"], row[k + "_hi"] = interval(delta[:, i])
        if method not in ("base", "template"):
            control = (
                "random" + ("-plane" if "-plane-" in method else "") + "-" + method[-1]
            )
            change = values[:, 0] - data[control][:, 0]
            row["vs_random"] = change.mean()
            row["random_lo"], row["random_hi"] = interval(change)
        yield row


if __name__ == "__main__":
    writer = None
    for filename in sys.argv[1:]:
        for r in summarize(Path(filename)):
            if writer is None:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=[*r, "vs_random", "random_lo", "random_hi"]
                )
                writer.writeheader()
            writer.writerow(r)
