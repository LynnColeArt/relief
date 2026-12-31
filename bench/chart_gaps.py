"""Compare short chords with longer Hermite bridges under missing evidence."""

import argparse
from pathlib import Path

import numpy as np
from chart_controls import shape
from flank_lab import screened
from identity_score import write
from scipy.ndimage import distance_transform_edt
from terrain_chart import bridge, harmonic


def run():
    for kind in ("wave", "bend", "branch"):
        for angle in (0, 25, 50, 75):
            z, r, d, mask, q = shape(kind, angle)
            for width in (6, 14):
                lost = r & (abs(q) < width)
                raw = r & ~lost
                for name, limit, curve in [
                    ("short", 24, False),
                    ("long", 44, False),
                    ("curved", 44, True),
                ]:
                    rep = bridge(raw, d, limit, curve)
                    added = rep & ~raw
                    u = harmonic(rep, d)
                    yield {
                        "kind": kind,
                        "angle": angle,
                        "gap": width,
                        "method": name,
                        "added": added.sum(),
                        "lost": lost.sum(),
                        "hits": (distance_transform_edt(~added)[lost] <= 1.5).sum()
                        if added.any()
                        else 0,
                        "false": (distance_transform_edt(~r)[added] > 1.5).sum(),
                        "rmse": np.mean((screened(u * u * (3 - 2 * u)) - z)[mask] ** 2)
                        ** 0.5,
                    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    write(p.parse_args().out, list(run()))
