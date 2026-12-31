"""Isolate the wrong-nearest-valley failure with known asymmetric profiles."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from flank_lab import proximity, route, screened
from identity_score import write


def profiles(skew):
    # A gently wandering ridge between vertical valley floors.
    y, x = np.indices((128, 129))
    peak = 64 + np.rint(skew * np.cos(2 * np.pi * y / 128))
    # C1 flanks, with a non-cubic profile to avoid fitting our interpolator.
    t = np.where(x <= peak, x / peak, (128 - x) / (128 - peak))
    z = 0.5 - 0.5 * np.cos(np.pi * t)
    trace = np.zeros_like(x, dtype=np.uint8)
    cv.polylines(
        trace, [np.stack((peak[:, 0], y[:, 0]), axis=1).astype(np.int32)], False, 1
    )
    return z, trace.astype(bool), (x == 0) | (x == 128), x < peak


def run():
    for skew in (0, 12, 24, 36):
        z, r, d, left = profiles(skew)
        zero = np.zeros_like(z)
        for fault in ("clean", "gap", "decoy"):
            barrier = r.copy()
            seed = d.copy()
            if fault == "gap":
                barrier[50:78] = False
            if fault == "decoy":
                seed[20:108, 48] = True
            mask = ~(r | d)
            for method in ("nearest", "routed", "strict"):
                if method == "nearest":
                    dv, owner = proximity(seed)
                    dr, _ = proximity(barrier)
                else:
                    dv, owner = route(seed, barrier, zero, method == "strict")
                    dr, _ = route(barrier, seed, zero, method == "strict")
                hit = (owner % z.shape[1]) == np.where(left, 0, 128)
                u = dv / np.maximum(1, dr + dv)
                fit = screened(u * u * (3 - 2 * u))
                yield {
                    "skew": skew,
                    "fault": fault,
                    "method": method,
                    "correct": hit[mask].mean(),
                    "rmse": np.mean((fit - z) ** 2) ** 0.5,
                    "volume": abs(fit.mean() - z.mean()),
                    "shape": np.corrcoef(z.ravel(), fit.ravel())[0, 1],
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    write(p.parse_args().out, list(run()))
