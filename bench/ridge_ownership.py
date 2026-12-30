"""Known foreground boundaries and channel centrelines for geometry audits."""

import argparse
from pathlib import Path

import numpy as np
from identity_score import write
from ridge_controls import cases, channels, render
from ridge_lab import solve
from ridge_photos import boundary
from volume_shape import interior


def evaluate(out):
    streams = []
    layers = []
    for i, y, skew, body in cases(11956):
        if skew != 0.4:
            continue
        h, w = body.shape
        row = np.arange(h)[:, None]
        ground = channels(body)
        mask = interior(y, h)
        for light in ("side", "reverse", "paint"):
            image = render(ground, y, light)
            fit = solve(image, y)
            # Evaluate channel coverage at known visible rows.
            for center in (95, 240, 385):
                curve = center + 14 * np.sin(0.028 * row + center)
                close = abs(np.arange(w) - curve) <= 5
                visible = np.any(close & mask, axis=1)
                found = np.any(close & (fit.lines < 0), axis=1)
                streams.append(
                    {
                        "case": i,
                        "light": light,
                        "center": center,
                        "coverage": found[visible].mean(),
                    }
                )
        obs = np.repeat(render(body, y, "side")[..., None], 3, axis=2)
        top = 0.74 * h + 18 * np.sin(np.arange(w) * 0.016 + i)
        foreground = row >= top
        for name, color in (
            ("green", [0.18, 0.38, 0.12]),
            ("gray", [0.30, 0.30, 0.30]),
            ("warm", [0.51, 0.34, 0.2]),
        ):
            scene = np.where(foreground[..., None], color, obs)
            edge = boundary(scene, y)
            rec = {
                "case": i,
                "material": name,
                "detected": int(edge is not None),
                "mae": "",
                "spill": "",
                "lost": "",
            }
            if edge is not None:
                owner = row < edge
                rec.update(
                    mae=abs(edge - top).mean(),
                    spill=owner[foreground].mean(),
                    lost=(~owner)[mask & ~foreground].mean(),
                )
            layers.append(rec)
    write(out / "streams.csv", streams)
    write(out / "ownership.csv", layers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    evaluate(p.parse_args().out)
