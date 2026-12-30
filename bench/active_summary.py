"""Summarize classifications while retaining abstentions and offset errors."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

from identity_score import write


def summarize(folder):
    counts = defaultdict(lambda: [0] * 6)
    for file, columns in [
        ("decisions", ("mode", "angle")),
        ("aliases", ("bank", "arm")),
        ("travel", ("limit",)),
        ("fine", ("limit",)),
    ]:
        with (folder / (file + ".csv")).open() as stream:
            for r in csv.DictReader(stream):
                raised = float(r["shift"]) > 0
                state = r["state"]
                keys = ["-".join(r[k] for k in columns)]
                if r.get("pick") == "1":
                    keys.append(r["mode"] + "-planner")
                for policy in keys:
                    values = counts[file, policy, r["shift"]]
                    values[0] += 1
                    values[1] += state == ("raised" if raised else "flat")
                    values[2] += state == "unknown"
                    values[3] += state == "flat" and raised
                    values[4] += state == "raised" and not raised
                    values[5] += bool(
                        raised
                        and state == "raised"
                        and r.get("estimate")
                        and r["estimate"] != r["shift"]
                    )
    names = (
        "lab",
        "policy",
        "shift",
        "trials",
        "correct",
        "unknown",
        "false_flat",
        "false_raised",
        "offset_errors",
    )
    write(
        folder / "summary.csv",
        [dict(zip(names, (*k, *v), strict=True)) for k, v in counts.items()],
    )


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
