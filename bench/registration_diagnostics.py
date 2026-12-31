"""Test competing displacements and deliberate skyline shifts."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from channel_checks import RIDGE_X, RIDGE_Y
from chroma_lab import rgb
from depth_sky import ridge
from geometry_diffusion import SCENES
from identity_score import write
from locking_lab import ENC, SEEDS
from locking_score import anchor_name
from observable_score import luma
from registration_edges import competing
from registration_repair import deformation, trace
from resolution_score import resize


def shifted(root, enc, seed):
    """Deliberately disturb the generated skyline, then recover from depth."""
    anchor = rgb(root / "g74/run" / anchor_name("field", enc, seed))
    measured = trace(anchor)
    target = ridge(luma(root / "g66/run/field-base.png"))
    image = resize(anchor, (768, 1024))

    def read(a):
        return trace(resize(a, anchor.shape[:2]))

    from registration_edges import warp

    for amount in (-20, 20):
        disturbed = warp(
            image, deformation(image.shape[:2], measured, measured + amount)
        ).clip(0, 1)
        estimate = read(disturbed)
        for arm, goal in [
            ("disturbed", estimate),
            ("repaired", target),
            ("oracle", measured),
        ]:
            flow = deformation(image.shape[:2], estimate, goal)
            final = read(warp(disturbed, flow).clip(0, 1))
            yield {
                "encoding": enc,
                "seed": seed,
                "amount": amount,
                "arm": arm,
                "anchor_mae": abs(final - measured).mean(),
                "photo_mae": abs(final[RIDGE_X] - RIDGE_Y).mean(),
                "min_scale": 1 + np.diff(flow[:, :, 1], axis=0).min(),
            }


def run(root):
    cv.setNumThreads(1)
    folder = root / "g78"
    rows = []
    shifts = []
    for s in SCENES:
        for c in ENC:
            b = luma(folder / f"run/{s}-{c}-donor.png").astype("f")
            for seed in SEEDS:
                a = luma(folder / f"run/{s}-{c}-{seed}-anchor.png").astype("f")
                (dx, dy), (xx, yy), top, second = competing(a, b)
                rows.append(
                    {
                        "scene": s,
                        "encoding": c,
                        "seed": seed,
                        "dx": dx,
                        "dy": dy,
                        "alternate_x": xx,
                        "alternate_y": yy,
                        "peak": top,
                        "margin": top - second,
                    }
                )
                if s == "field":
                    shifts.extend(shifted(root, c, seed))
    write(folder / "peaks.csv", rows)
    write(folder / "shift.csv", shifts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
