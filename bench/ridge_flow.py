"""Do inferred fronts predict downhill paths? Orthographic gravity is +row."""

import argparse
import csv
from pathlib import Path

import numpy as np
from identity_score import write
from ridge_controls import cases, channels
from ridge_lab import deform
from volume_lab import axis


def flow(z, starts, row):
    # On (x,y,z(x,y)), projection of gravity onto the tangent plane gives
    # dx/dy = -zx*zy/(1+zx^2). Follow rows with a midpoint step.
    dy, dx = np.gradient(z * len(z))
    slope = -dx * dy / (1 + dx**2)
    path = [starts]
    x = np.arange(z.shape[1])
    for k in range(row, len(z) - 1):
        here = path[-1]
        mid = here + 0.5 * np.interp(here, x, slope[k])
        path.append(
            np.clip(here + np.interp(mid, x, 0.5 * (slope[k] + slope[k + 1])), 0, x[-1])
        )
    return np.array(path)


def evaluate(folder):
    with (folder / "controls.csv").open() as f:
        rows = {
            (int(r["case"]), float(r["skew"]), r["variant"]): r
            for r in csv.DictReader(f)
        }
    report = []
    for i, y, s, t in cases(8361):
        if s == 0:
            continue
        h, w = t.shape
        x = np.linspace(42, w - 42, 33)
        start = int(y.max()) + 12
        z = axis(y, h) - 0.015
        for variant in ("side", "reverse", "paint", "split", "frontal", "gully"):
            row = rows[i, s, variant]
            truth = channels(t) if variant == "gully" else t
            target = flow(truth, x, start)
            rec = {"case": i, "skew": s, "variant": variant}
            for arm in ("prior", "tone", "line", "gate"):
                if arm == "gate":
                    skew = float(row["joint"]) if row["status"] == "accepted" else 0
                elif arm == "prior":
                    skew = 0
                else:
                    skew = float(row[arm])
                estimate = deform(z + 0.015, skew) - 0.015
                # Match volume only over the region traversed by the paths.
                gain = truth[start:].sum() / estimate[start:].sum()
                traj = flow(gain * estimate, x, start)
                rec[arm] = abs(traj - target).mean()
                rec[arm + "_end"] = abs(traj[-1] - target[-1]).mean()
            report.append(rec)
    write(folder / "flow.csv", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    evaluate(p.parse_args().folder)
