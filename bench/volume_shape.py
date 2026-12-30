"""Shape tests on analytic surfaces and on the unquantized photo hypotheses."""

import argparse
import itertools
from pathlib import Path

import cv2 as cv
import numpy as np
from diffusion_score import smooth
from identity_score import write
from peak_lab import mass
from scipy.signal import find_peaks
from volume_lab import SCENES, axis, rounded, volume


def models(y, h):
    return {
        "mass": mass(y, h),
        "broad": volume(y, h, False),
        "flow": volume(y, h),
        "round": rounded(y, h),
        "axis": axis(y, h),
    }


def extrema(y):
    peaks = find_peaks(-y, distance=36, prominence=14)[0]
    saddles = np.array(
        [p + np.argmax(y[p : q + 1]) for p, q in itertools.pairwise(peaks)], dtype=int
    )
    return peaks, saddles


def interior(y, h):
    land = (np.arange(h)[:, None] >= y).astype(np.uint8)
    return cv.distanceTransform(land, cv.DIST_L2, 5) > 14


def curvature_field(z):
    # Hessian magnitude in the projected depth map.
    dy, dx = np.gradient(smooth(z, 2))
    yy, yx = np.gradient(dy)
    xx = np.gradient(dx, axis=1)
    return np.sqrt(xx**2 + 2 * yx**2 + yy**2)


def bend(z, mask, reference=None):
    curvature = curvature_field(z)
    region = mask.copy()
    region[-10:] = False
    region[:, :10] = region[:, -10:] = False
    return np.quantile(curvature[region], 0.99) / np.std(
        (z if reference is None else reference)[region]
    )


def contrast(z, y):
    p, s = extrema(y)
    if not len(s):
        return np.nan
    row = np.minimum(y[s] + 24, len(z) - 1)
    return ((z[row, p[:-1]] + z[row, p[1:]]) * 0.5 - z[row, s]).mean()


def synthetic(seed=7243):
    # Orthographic depth sections. Distinct fronts have exactly the same silhouette.
    h, w = 288, 512
    x = np.arange(w)
    rng = np.random.default_rng(seed)
    for i in range(12):
        centers = [95, 250, 405] + rng.uniform(-18, 18, 3)
        widths = rng.uniform(26, 54, 3)
        heights = rng.uniform(70, 125, 3)
        y = np.rint(
            173
            - np.sum(
                heights * np.exp(-0.5 * ((x[:, None] - centers) / widths) ** 2), axis=1
            )
        ).astype(int)
        drop = np.maximum(0, (np.arange(h)[:, None] - y) / h)
        for kind, truth in (
            ("parabola", np.sqrt(drop)),
            ("linear", drop),
            ("asymmetric", np.sqrt(drop) * (0.55 + 0.85 * x / w)),
        ):
            yield i, y, kind, truth


def evaluate(out, run):
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    last = None
    for i, y, kind, truth in synthetic():
        if last != i:
            surfaces = models(y, len(truth))
            last = i
        mask = interior(y, len(truth))
        for arm, z in surfaces.items():
            # Oracle scale/offset for shape error only. Fit a shared scalar on the
            # lower part, reserving the upper relief for a volume check.
            a = np.column_stack((z[mask], np.ones(mask.sum())))
            scale, offset = np.linalg.lstsq(a, truth[mask], rcond=None)[0]
            fitted = scale * z + offset
            rmse = np.sqrt(np.mean((fitted[mask] - truth[mask]) ** 2)) / np.std(
                truth[mask]
            )
            raw = z - 0.1
            base = mask & (np.arange(len(z))[:, None] >= 0.8 * len(z))
            cap = mask & ~base
            gain = truth[base].sum() / raw[base].sum()
            rows.append(
                {
                    "case": i,
                    "kind": kind,
                    "arm": arm,
                    "nrmse": rmse,
                    "bend_error": bend(fitted - truth, mask, truth),
                    "cap_volume_error": abs(
                        (raw[cap].sum() * gain / truth[cap].sum()) - 1
                    ),
                    "saddle_ratio": contrast(fitted, y) / contrast(truth, y),
                }
            )
    write(out / "synthetic.csv", rows)
    for kind in ("linear", "parabola", "asymmetric"):
        for arm in surfaces:
            group = [r for r in rows if r["arm"] == arm and r["kind"] == kind]
            print(
                kind,
                arm,
                np.nanmedian(
                    [
                        [
                            r[k]
                            for k in (
                                "nrmse",
                                "cap_volume_error",
                                "saddle_ratio",
                                "bend_error",
                            )
                        ]
                        for r in group
                    ],
                    axis=0,
                ).round(3),
            )
    photo = []
    for scene in SCENES:
        y = np.loadtxt(run / f"{scene}.txt", dtype=int)
        h = len(cv.imread(str(run / f"{scene}-mass.png")))
        if np.median(y) < 0.1 * h:
            continue
        mask = interior(y, h)
        for arm, z in models(y, h).items():
            c = contrast(z, y)
            photo.append(
                {
                    "scene": scene,
                    "arm": arm,
                    "bend": bend(z, mask),
                    "saddle": c / np.std(z[mask]) if np.isfinite(c) else "",
                }
            )
    write(out / "surface.csv", photo)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    evaluate(args.out, args.run)
