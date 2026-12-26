"""Paired mean differences, resampling entire head identities or reference images."""

import argparse
import csv
from pathlib import Path

import numpy as np


def summarize(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    staged = "picked_order" in rows[0]
    models = (
        ("base", "order", "prune", "both", "pick", "defer")
        if staged
        else ("base", "weak", "new")
    )
    # On heads only, counts and outcomes refer to the same image. Reference
    # rows mix original counts with inserted-object outcomes.
    nonlocal_run = "coverage" in rows[0] and "links" in rows[0]
    if nonlocal_run:
        models = ("base", "local", "shrink", "linked")
    reassign = "four_iou" in rows[0]
    if reassign:
        models = ("base", "one", "four")
    structural = "links_primitive" in rows[0]
    if structural:
        models = ("base", "gate", "b5", "repeat", "b6")
    bands = "separated_fine" in rows[0] or "separated_resize" in rows[0]
    if bands:
        models = ("base", "legacy", "blur", "original", "middle", "separated")
    count_control = staged and "key" in rows[0]
    for key in rows[0]:
        if not key.startswith("base_"):
            continue
        metric = key[5:]
        groups = {}
        for r in rows:
            if not r[key]:
                continue
            unit = r["id"] if "id" in r else r["key"].rsplit("-", 1)[0]
            scores = [float(r[p + "_" + metric]) for p in models]
            if count_control:
                lean = (
                    "both"
                    if int(r["both_owners"]) < int(r["prune_owners"])
                    else "prune"
                )
                scores.append(float(r[lean + "_" + metric]))
            groups.setdefault(unit, []).append(scores)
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
        for i, model in enumerate(models):
            result["transport" if model == "new" else model] = values[:, i].mean()
        if bands:
            contrasts = [(5, i, "separated_vs_" + models[i]) for i in range(5)]
            if metric == "excess":
                lo, hi = np.percentile(means[:, 5], [2.5, 97.5])
                result.update(
                    zero_low=lo, zero_high=hi, beats_zero=(values[:, 5] < 0).sum()
                )
        elif structural:
            contrasts = [
                (1, 0, "gate_vs_base"),
                (2, 0, "b5_vs_base"),
                (2, 1, "b5_vs_gate"),
                (3, 0, "repeat_vs_base"),
                (4, 0, "b6_vs_base"),
                (4, 2, "b6_vs_b5"),
                (4, 3, "b6_vs_repeat"),
            ]
        elif nonlocal_run:
            contrasts = [
                (1, 0, "local_vs_base"),
                (3, 0, "linked_vs_base"),
                (3, 1, "linked_vs_local"),
                (3, 2, "linked_vs_shrink"),
            ]
        elif reassign:
            contrasts = [
                (1, 0, "one_vs_base"),
                (2, 0, "four_vs_base"),
                (2, 1, "four_vs_one"),
            ]
        elif staged:
            result["fewer"] = values[:, -1].mean() if count_control else ""
            contrasts = [(i, 0, models[i] + "_vs_base") for i in range(1, len(models))]
            contrasts.extend([(5, 2, "defer_vs_prune"), (5, 3, "defer_vs_both")])
            if count_control:
                contrasts.append((5, 6, "defer_vs_fewer"))
        else:
            contrasts = [(2, 0, "base"), (2, 1, "weak")]
        for target, reference, model in contrasts:
            delta = values[:, target] - values[:, reference]
            low, high = np.percentile(
                means[:, target] - means[:, reference], [2.5, 97.5]
            )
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
        writer = csv.DictWriter(f, dict.fromkeys(k for row in stats for k in row))
        writer.writeheader()
        writer.writerows(stats)
