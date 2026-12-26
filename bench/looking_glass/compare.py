"""Check polarity and report intervention effects on distinct inputs."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from probe import relief, table


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def correlation(a, b):
    return (
        np.corrcoef(a.ravel(), b.ravel())[0, 1] if np.ptp(a) and np.ptp(b) else np.nan
    )


def main(folder, lib):
    solve = relief(lib)
    scores = rows(folder / "scores.csv")
    cases = []
    for r in scores:
        key = r["case"]
        data = np.load(folder / (key + ".npz"))
        m = data["mask"]
        gt = data["truth"][m]
        a = data["relief"][m]
        b = data["network"][m]
        angle = None
        if key.startswith("wave"):
            angle = 0
        if key in ("sphere", "textured"):
            angle = -135
        if key == "relit":
            angle = 45
        manual = (
            solve(data["input"][:, :, ::-1], np.radians(angle))[m]
            if angle is not None
            else None
        )
        vertical = np.nonzero(m)[0]
        cases.append(
            {
                "case": key,
                "network": correlation(b, gt),
                "natural": correlation(a, gt),
                "known_light": correlation(manual, gt) if manual is not None else None,
                "vertical_r": correlation(b, vertical),
                "systems_r": correlation(a, b),
            }
        )
    table(folder / "comparison.csv", cases)
    assert len(scores) == len({r["case"] for r in scores})
    for field in ["input", "network", "relief"]:
        np.testing.assert_array_equal(
            np.load(folder / "paint.npz")[field], np.load(folder / "shadow.npz")[field]
        )
    test = {
        r["case"] for r in scores if r["calibration"] == "0" and r["case"] != "paint"
    }
    choice = json.loads((folder / "selection.json").read_text())
    interventions = rows(folder / "interventions.csv")
    aff = rows(folder / "affinity.csv")
    results = []
    for block in range(12):
        for head in range(6):

            def match(r, block=block, head=head):
                return (
                    int(r["block"]) == block
                    and int(r["head"]) == head
                    and r["case"] in test
                )

            label = choice[block][head]
            a = list(filter(match, aff))
            values = list(filter(match, interventions))
            assert len(a) == len(test) and len(values) == 3 * len(test)
            rec = {
                "block": block,
                "head": head,
                "kernel": label,
                "affinity": np.mean([float(r[label]) for r in a]),
                "cls": np.mean([float(r["cls"]) for r in a]),
                "radius": np.mean([float(r["radius"]) for r in a]),
            }
            for mode in ("filter", "uniform", "zero"):
                selected = [r for r in values if r["mode"] == mode]
                rec[mode] = np.mean([float(r["output_r"]) for r in selected])
            results.append(rec)
    table(folder / "heads.csv", results)
    print(
        "mean output correlation",
        {k: np.mean([r[k] for r in results]) for k in ("filter", "uniform", "zero")},
    )
    print(
        "filter beats uniform", sum(r["filter"] > r["uniform"] + 1e-6 for r in results)
    )
    print(
        "joint median",
        np.median([float(r["joint_r"]) for r in scores if r["case"] in test]),
    )
    print(
        "max errors",
        {
            k: max(float(r[k] or 0) for r in scores)
            for k in ("trace_max", "attention_max", "batch_max")
        },
    )
    for r in sorted(results, key=lambda a: a["zero"])[:4]:
        print(r)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
