"""Pool Atlas V trials and compute tie-aware ranking and calibration metrics."""

import json
import sys
from itertools import groupby
from pathlib import Path


def summarize(label, trials):
    # Scan scores low to high. A hit outranks every lower miss and
    # earns half credit against each equal-score miss.
    bins = [0.0] * 20
    hits = misses = pairs = kept = correct = 0
    brier = confidence = 0.0
    for p, group in groupby(sorted(trials), key=lambda t: t[0]):
        wins = losses = 0
        for _, hit in group:
            wins += hit
            losses += not hit
        pairs += wins * (misses + 0.5 * losses)
        hits += wins
        misses += losses
        if p >= 0.90:
            kept += wins + losses
            correct += wins
        confidence += p * (wins + losses)
        brier += wins * (1 - p) ** 2 + losses * p**2
        bins[min(19, int(20 * p))] += p * (wins + losses) - wins

    n = hits + misses
    auc = f"{pairs / (hits * misses):.5f}" if hits and misses else "—"
    accuracy = f"{correct / kept:.3%}" if kept else "—"
    print(label, n, f"{hits/n:.3%}", f"{confidence/n:.3%}",
          f"{kept/n:.3%}", accuracy, f"{brier/n:.5f}",
          f"{sum(map(abs, bins))/n:.3%}", auc, sep="\t")


def report(directory):
    groups = {}
    with (directory / "trials.jsonl").open() as source:
        for line in source:
            cell = json.loads(line)
            if cell["added"] is None:
                continue
            key = cell["config"]["azimuth"], cell["target"]["k"]["x"]
            group = groups.setdefault(key, [])
            for trial in cell["trials"]:
                estimate = trial["estimate"]
                group.append((estimate["confidence"] if estimate else 0, trial["hit"]))

    print(directory)
    print("group", "tiles", "hits", "mean", "kept", "accuracy", "Brier", "ECE", "AUC", sep="\t")
    for angle in (None, 85, 90):
        for target in (None, 3, 4, 5):
            rows = (t for (a, k), g in groups.items()
                    if angle in (None, a) and target in (None, k) for t in g)
            summarize(f"{angle or '*'}/{target or '*'}", rows)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        report(Path(arg))
