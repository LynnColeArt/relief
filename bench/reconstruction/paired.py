"""Pool the Atlas VI paired decisions at a fixed 90% cutoff."""

import csv
import sys
from collections import Counter
from pathlib import Path

STATES = ("low", "miss", "hit")


def summarize(label, counts):
    old = sum(counts["miss_" + j] for j in STATES)
    new = sum(counts[i + "_miss"] for i in STATES)
    lost = counts["hit_low"] + counts["hit_miss"]
    correct = sum(counts[i + "_hit"] for i in STATES)
    kept = correct + new
    assert kept == counts["kept_90"] and correct == counts["correct_90"]
    reduction = f"{1-new/old:.2%}" if old else "—"
    accuracy = f"{correct/kept:.3%}" if kept else "—"
    print(label, old, counts["miss_hit"], counts["miss_low"], counts["miss_miss"],
          counts["low_miss"] + counts["hit_miss"], lost, new, reduction,
          f"{kept/counts['trials']:.3%}", accuracy, sep="\t")


def report(directory):
    groups = {}
    with (directory / "summary.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            counts = Counter({i + "_" + j: int(row[i + "_" + j])
                              for i in STATES for j in STATES})
            assert counts.total() == int(row["trials"])
            for key in ("trials", "kept_90", "correct_90"):
                counts[key] = int(row[key])
            angle = row["azimuth"]
            for label in ("all", angle, angle + "/" + row["target_x"]):
                groups.setdefault(label, Counter()).update(counts)

    print(directory)
    print("group", "old", "fixed", "held", "remain", "fresh", "lost hits",
          "new", "reduction", "coverage", "accuracy", sep="\t")
    for label, counts in groups.items():
        summarize(label, counts)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        report(Path(arg))
