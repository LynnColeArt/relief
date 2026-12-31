"""Known shifts, repeated bays and occluded regions for G78–80."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from diffusion_score import smooth
from identity_score import write
from registration_edges import competing, confidence, flow_pair, seeded_flow, warp


def fixture(seed, offset, repeated, occlude):
    rng = np.random.default_rng(seed)
    h, w = 240, 384
    y, x = np.indices((h, w))
    texture = rng.random((h, 32 if repeated else w)).astype("f")
    texture = cv.resize(cv.resize(texture, None, fx=0.33, fy=0.33), texture.shape[::-1])
    if repeated:
        texture = np.tile(texture, (1, 12))
    base = 0.22 + 0.42 * texture + 0.22 * (x % 32 < 5) + 0.08 * (y % 32 < 4)
    original = smooth(base.astype("f"), 0.8)

    # Vertical translations vary smoothly across the facade. Horizontal
    # translation is constant, so the backward map is analytic.
    def dy(x):
        return offset * 0.25 * np.sin(x / 38)

    flow = np.stack([np.full_like(x, offset), dy(x)], axis=2).astype("f")
    inv = np.stack([np.full_like(x, -offset), -dy(x - offset)], axis=2).astype("f")
    donor = warp(original, inv)
    anchor = smooth(original, 1.3)
    hidden = np.zeros((h, w), bool)
    if occlude:
        block = (x >= 128) & (x < 240) & (y >= 48) & (y < 192)
        donor[block] = 0.2 + smooth(rng.random((h, w)).astype("f"), 2)[block] * 0.7
        hidden = (
            (x + offset >= 128)
            & (x + offset < 240)
            & (y + dy(x) >= 48)
            & (y + dy(x) < 192)
        )
    region = (x >= 32) & (x < w - 32) & (y >= 24) & (y < h - 24)
    return anchor, donor, original, flow, region, hidden


def evaluate():
    cv.setNumThreads(1)
    for seed in (45, 198):
        for offset in (0, 4, 10, 20):
            for repeated in (False, True):
                for occlude in (False, True):
                    a, b, truth, f, region, hidden = fixture(
                        seed, offset, repeated, occlude
                    )
                    guess, back = flow_pair(a, b)
                    trust = confidence(a, b, guess, back)
                    valid = region & ~hidden
                    accepted = (trust > 0.5) & valid
                    err = np.linalg.norm(f - guess, axis=-1)
                    first, second, peak, next_peak = competing(a, b)
                    initialized = seeded_flow(a, b, first)
                    error = np.linalg.norm(f - initialized, axis=-1)

                    def rmse(image, valid=valid, truth=truth):
                        return np.sqrt(np.mean((image[valid] - truth[valid]) ** 2))

                    yield {
                        "seed": seed,
                        "offset": offset,
                        "repeated": int(repeated),
                        "occluded": int(occlude),
                        "first": first[0],
                        "second": second[0],
                        "peak": peak,
                        "margin": peak - next_peak,
                        "seeded": (error[valid] < 2).mean(),
                        "median": np.median(err[valid]),
                        "inliers": (err[valid] < 2).mean(),
                        "coverage": accepted.sum() / valid.sum(),
                        "accepted_inliers": (err[accepted] < 2).mean()
                        if accepted.any()
                        else "",
                        "hidden_accepted": (trust[hidden] > 0.5).mean()
                        if hidden.any()
                        else "",
                        "before": rmse(b),
                        "after": rmse(warp(b, guess)),
                        "oracle": rmse(warp(b, f)),
                    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    folder = p.parse_args().root / "g78"
    folder.mkdir(exist_ok=True, parents=True)
    write(folder / "controls.csv", list(evaluate()))
