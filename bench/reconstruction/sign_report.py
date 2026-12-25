"""Compare the sign decision, its repeatability screen and equal-coverage ranking."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys

STATES = ("low", "miss", "hit")


def probability(t):
    return t["estimate"]["confidence"] if t["estimate"] else 0


def state(t, p):
    return "low" if p < 0.9 else "hit" if t["hit"] else "miss"


def ranked(scores, kept):
    """Expected misses at fixed coverage, splitting a boundary tie uniformly."""
    scores.sort(reverse=True)
    if not kept:
        return None, 0
    cutoff = scores[kept - 1][0]
    i = kept - 1
    while i and scores[i - 1][0] == cutoff:
        i -= 1
    j = kept
    while j < len(scores) and scores[j][0] == cutoff:
        j += 1
    errors = sum(not hit for _, hit in scores[:i])
    tied = sum(not hit for _, hit in scores[i:j])
    return cutoff, errors + tied * (kept - i) / (j - i)


def report(directory):
    original, inferred = [], []
    totals = Counter()
    cells = iter(csv.DictReader((directory / "summary.csv").read_text().splitlines()))
    with (directory / "trials.jsonl").open() as source:
        for line in source:
            cell = json.loads(line)
            if cell["added"] is None:
                continue
            counts = Counter()
            for t in cell["trials"]:
                prev, audit = t["previous"], t["audit"]
                p, q = probability(prev), probability(t)
                u = audit["uncapped"] if audit else q
                assert 0 <= q <= u <= 1
                a, b = state(prev, p), state(t, q)
                counts[a + "_" + b] += 1
                counts["raw_" + a + "_" + state(t, u)] += 1
                if a == "miss":
                    totals["old misses now geometrically correct"] += t["hit"]
                    totals["old misses now correct and withheld"] += t["hit"] and b == "low"
                if audit and audit["reversed"]:
                    counts["reversals"] += 1
                    totals["reversals to correct"] += not prev["hit"] and t["hit"]
                    totals["reversals to wrong"] += prev["hit"] and not t["hit"]
                if cell["config"]["azimuth"] == 90:
                    original.append((p, prev["hit"]))
                    inferred.append((u, t["hit"]))
                    totals["retained at 90 degrees"] += q >= 0.9
            row = next(cells)
            for key in ["reversals"] + [prefix + a + "_" + b for prefix in ("", "raw_")
                                         for a in STATES for b in STATES]:
                assert int(row[key]) == counts[key], key
            totals.update(counts)
    assert next(cells, None) is None
    print(directory)
    for key, value in sorted(totals.items()):
        print(key, value)
    for label, scores in (("VI", original), ("VII uncapped", inferred)):
        cutoff, misses = ranked(scores, totals["retained at 90 degrees"])
        print(label, "matched cutoff", cutoff, "errors", misses)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        report(Path(arg))
