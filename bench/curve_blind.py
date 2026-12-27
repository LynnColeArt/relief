"""Construct unobservable smooth bumps between shadow edges on a plane."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from cast_lab import save
from curve_receiver import GAP, X, Y, templates


def cast(m, q, z):
    return cv.remap(m, (X - q * (GAP - z)).astype("f"), Y, cv.INTER_LINEAR)


def counterexample(patterns, q):
    # Stay inside the frame and away from every transition in every exposure.
    safe = np.ones_like(X, dtype="uint8")
    for m in patterns:
        plane = cast(m, q, 0)
        constant = (plane == 0) | (plane == 1)
        safe &= constant & (
            cv.morphologyEx(plane, cv.MORPH_GRADIENT, np.ones((3, 3), "uint8")) == 0
        )
    inside = np.pad(safe, 1)
    r = cv.distanceTransform(inside, cv.DIST_L2, cv.DIST_MASK_PRECISE)[1:-1, 1:-1]
    y, x = np.unravel_index(r.argmax(), r.shape)
    # Pair a bump with an equal depression to preserve mean height.
    support = np.minimum(r, np.hypot(X - x, Y - y) / 2)
    v, u = np.unravel_index(support.argmax(), r.shape)
    radius = float(support[v, u]) * 0.65
    if radius < 1:
        raise ValueError("No sufficiently large gap")

    def cap(i, j):
        return (
            0.25
            * radius
            * np.maximum(0, 1 - ((X - i) ** 2 + (Y - j) ** 2) / radius**2) ** 3
        )

    bump = (cap(x, y) - cap(u, v)).astype("f")
    err = max(float(abs(cast(m, q, bump) - cast(m, q, 0)).max()) for m in patterns)
    return {
        "x": x,
        "y": y,
        "u": u,
        "v": v,
        "radius": radius,
        "peak": bump.max(),
        "mean": bump.mean(),
        "difference": err,
    }


def run(source, out):
    with np.load(source) as masks:
        library = [masks[k] for k in masks.files]
    rows = []
    for seed in range(24):
        masks = templates(library, seed)
        for count in (1, 3):
            rows.append(
                dict(seed=seed, count=count, **counterexample(masks[:count], 0.65))
            )
    save(out / "blind.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("templates", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    run(args.templates, args.output)
