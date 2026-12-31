"""G62–64. Rotation, bifurcation, occluded anchors and rival flow metrics."""

import argparse
from pathlib import Path

import numpy as np
from dual_traces import thin
from flank_lab import screened
from flank_spans import spans
from identity_score import write
from scipy.ndimage import distance_transform_edt
from terrain_chart import along, bridge, harmonic, select


def shape(kind, angle):
    y, x = np.indices((161, 161), dtype=float) - 80
    t = np.deg2rad(angle)
    s = x * np.cos(t) + y * np.sin(t)
    q = y * np.cos(t) - x * np.sin(t)
    peak = 12 + 9 * np.sin(q / 21)
    if kind == "bend":
        s = s - 10 * np.cos(q / 19)
    if kind == "branch":
        split = np.maximum(0, 0.55 * (q + 15))
        s = np.abs(s)
        peak = split
        # New tributary gradually incises between the two separating crests.
        inside = 0.5 + 0.5 * np.cos(np.pi * (1 - s / np.maximum(1, peak)))
        z = np.where(
            s < peak,
            1 - (1 - inside) * np.minimum(1, peak / 16),
            0.5 + 0.5 * np.cos(np.pi * (s - peak) / (55 - peak)),
        )
        valley = (abs(s - 55) < 0.75) | ((s < 0.75) & (peak >= 16))
    else:
        u = np.where(s < peak, (s + 55) / (55 + peak), (55 - s) / (55 - peak))
        z = 0.5 - 0.5 * np.cos(np.pi * u)
        valley = abs(abs(s) - 55) < 0.75
    bounds = (abs(q) < 71) & (abs(s) < 55)
    ridge = (abs(s - peak) < 0.85) & (abs(q) < 74)
    valley &= abs(q) < 74
    # Retain a margin from the end of the modeled strip.
    mask = bounds & (abs(q) < 50) & (abs(x) < 71) & (abs(y) < 71)
    return z, thin(ridge), thin(valley), mask, q


def evaluate():
    rows = []
    for kind in ("wave", "bend", "branch"):
        for angle in (0, 25, 50, 75):
            z, r, d, mask, q = shape(kind, angle)
            for gap in (0, 6, 14):
                broken = r & (abs(q) >= gap)
                repaired = bridge(broken, d)
                added = repaired & ~broken
                lost = r & ~broken
                k, _cost = select(broken, d)
                candidate = {
                    ratio: harmonic(repaired, d, ratio) for ratio in (1.0, 0.25, 4.0)
                }
                _, good, interior = along(candidate[k], repaired | d)
                fields = {"sections": spans(broken, d)[1]}
                for label, u in [
                    ("open", harmonic(broken, d)),
                    ("selected", candidate[k]),
                    *((str(i), v) for i, v in candidate.items()),
                ]:
                    fields[label] = u * u * (3 - 2 * u)
                for name, field in fields.items():
                    error = (screened(field) - z)[mask]
                    rows.append(
                        {
                            "kind": kind,
                            "angle": angle,
                            "gap": gap,
                            "method": name,
                            "ratio": k,
                            "rmse": np.sqrt(np.mean(error**2)),
                            "bias": error.mean(),
                            "added": added.sum(),
                            "recovered": (
                                distance_transform_edt(~repaired)[lost] <= 1.5
                            ).mean()
                            if lost.any()
                            else "",
                            "accepted": good[mask & interior].mean(),
                        }
                    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    write(p.parse_args().out, evaluate())
