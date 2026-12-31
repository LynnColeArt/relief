"""G81. Correct skyline position using the depth jump, without photo pixels."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from channel_checks import RIDGE_X, RIDGE_Y
from chroma_lab import rgb
from depth_sky import ridge
from diffusion_score import alignment, smooth
from identity_score import write
from locking_lab import ENC, SEEDS
from locking_score import anchor_name, free_name, transplant
from observable_score import luma
from ownership_votes import LUMA
from registration_edges import warp
from resolution_score import resize
from skyline import path
from transfer_lab import save


def trace(a):
    # Look for the transition from bright or blue sky to darker, greener ground.
    y = a @ LUMA
    sky = y + 0.65 * (a[:, :, 2] - a[:, :, 1])
    h = len(y)
    rows = np.arange(h)[:, None]
    response = sum(
        np.clip(-s * np.gradient(smooth(sky, s), axis=0), 0, 0.18) for s in (2, 5, 10)
    )
    zone = (rows > 0.39 * h) & (rows < 0.68 * h)
    return path(np.where(zone, 8 * response, -10.0))


def deformation(shape, current, target):
    h, w = shape

    def interpolate(r):
        return (
            cv.resize(r.astype("f")[None], (w, 1), interpolation=cv.INTER_LINEAR)[0]
            * h
            / 384
        )

    delta = interpolate(current - target)
    center = interpolate(target)
    sigma = max(65, float(np.max(abs(delta))))
    v = delta * np.exp(-0.5 * ((np.arange(h)[:, None] - center) / sigma) ** 2)
    # Keep the frame borders fixed.
    v *= np.minimum(1, np.minimum(np.arange(h), np.arange(h)[::-1])[:, None] / sigma)
    return np.stack((np.zeros_like(v), v), axis=2).astype("f")


def run(root):
    folder = root / "g78/sky"
    folder.mkdir(parents=True, exist_ok=True)
    target = ridge(luma(root / "g66/run/field-base.png"))
    source = resize(rgb(root / "g/input/field.png"), (384, 512))
    zone = (
        abs(np.arange(384)[:, None] - np.interp(np.arange(512), RIDGE_X, RIDGE_Y)) <= 18
    )
    rows = []
    print("Depth error", np.mean(abs(target[RIDGE_X] - RIDGE_Y)), flush=True)
    for c in ENC:
        donor = rgb(root / "g70/run" / free_name("field", c))
        for seed in SEEDS:
            anchor = rgb(root / "g74/run" / anchor_name("field", c, seed))
            current = trace(anchor)
            big = resize(anchor, donor.shape[:2])
            for arm, goal in [
                ("original", current),
                ("repaired", target),
                ("placebo", current - np.roll(current - target, 256)),
            ]:
                flow = deformation(big.shape[:2], current, goal)
                fixed = warp(big, flow).clip(0, 1)
                for suffix, image in [
                    ("", fixed),
                    ("detail", transplant(fixed, donor)),
                ]:
                    name = f"{c}-{seed}-{arm}{suffix}"
                    save(folder / f"{name}.png", image)
                    small = resize(rgb(folder / f"{name}.png"), anchor.shape[:2])
                    found = trace(small)
                    err = found[RIDGE_X] - RIDGE_Y
                    rows.append(
                        {
                            "encoding": c,
                            "seed": seed,
                            "arm": arm + suffix,
                            "mae": abs(err).mean(),
                            "bias": err.mean(),
                            "shape_mae": abs(err - err.mean()).mean(),
                            "edge": alignment(source @ LUMA, small @ LUMA, 2, 4, zone),
                            "min_scale": 1 + np.diff(flow[:, :, 1], axis=0).min(),
                        }
                    )
                    np.savez(folder / f"{name}.npz", trace=found, target=target)
    write(folder.parent / "sky.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
