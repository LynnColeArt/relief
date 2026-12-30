"""Score coarse visual marks and independently measure edge alignment in a fixed band."""

import csv
import sys
from pathlib import Path

import numpy as np
from channel_checks import RIDGE_X, RIDGE_Y
from diffusion_score import alignment, gray
from identity_score import write


def summarize(previous, out, marks):
    source = gray(out / "field-daysource.png")
    x = np.arange(source.shape[1])
    ridge = np.interp(x, RIDGE_X, RIDGE_Y)
    region = abs(np.arange(len(source))[:, None] - ridge) < 18
    rows = []
    with marks.open() as f:
        for r in csv.DictReader(f):
            arm, light, seed = r["arm"], r["light"], r["seed"]
            xs = [32, 144, 256, 368, 480]
            err = np.array([float(r[f"x{i}"]) for i in xs]) - ridge[xs]
            file = (
                previous / f"field-selectedcolor-{seed}.png"
                if arm == "previous"
                else out / f"field-{light}{arm}-{seed}.png"
            )
            b = gray(file)
            rows.append(
                {
                    "light": light,
                    "arm": arm,
                    "seed": seed,
                    "building": r["building"],
                    "mae": abs(err).mean(),
                    "bias": err.mean(),
                    "shape": abs(err - err.mean()).mean(),
                    "alignment": alignment(source, b, 2, 4, region),
                }
            )
    write(out / "placement.csv", rows)


if __name__ == "__main__":
    summarize(*map(Path, sys.argv[1:]))
