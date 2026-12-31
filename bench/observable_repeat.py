"""Can a linear detail response at one seed predict another seed's changes?"""

import argparse
from pathlib import Path

import numpy as np
from fixed_diffusion import SEEDS
from geometry_diffusion import SCENES
from identity_score import write
from observable import BANDS, octaves
from observable_score import luma
from scipy.fft import irfft2, rfft2
from scipy.ndimage import maximum_filter


def repeat(x, y, z):
    # Keep the fitted sign and gain. Penalize reversals on the other render.
    basis = np.stack([x, *np.gradient(x)]).reshape(3, -1)
    basis -= basis.mean(1, keepdims=True)
    inv = np.linalg.pinv(basis @ basis.T, hermitian=True)

    def fit(a, b):
        coeff = inv @ (basis @ a.ravel())
        pred = coeff @ basis
        return 1 - np.sum((pred - b.ravel()) ** 2) / max(np.sum(b * b), 1e-16)

    return 0.5 * (fit(y, z) + fit(z, y))


def jitter(x, y, radius=3):
    # Fit offsets only after comparing to equally optimized circular shifts.
    h, w = x.shape
    corr = irfft2(rfft2(x) * rfft2(y).conj(), s=x.shape)
    corr /= max(1e-16, np.linalg.norm(x) * np.linalg.norm(y))
    peak = maximum_filter(abs(corr), 2 * radius + 1, mode="wrap")
    i, j = np.ogrid[:h, :w]
    away = ((i >= h / 4) & (i <= 3 * h / 4)) | ((j >= w / 4) & (j <= 3 * w / 4))
    return peak[0, 0], np.quantile(peak[away], 0.95)


def evaluate(run):
    rows = []
    for scene in SCENES:
        for enc in ("", "color"):
            base = luma(run / f"{scene}-base{enc}.png")
            refs = [luma(run / f"{scene}-base{enc}-{seed}.png") for seed in SEEDS[:2]]
            for k in BANDS:
                name = f"{scene}-b{k}{enc}"
                x = octaves(luma(run / (name + ".png")) - base)[k]
                changes = [
                    luma(run / f"{name}-{seed}.png") - ref
                    for seed, ref in zip(SEEDS[:2], refs)
                ]
                y, z = [octaves(a)[k] for a in changes]
                offsets = [jitter(x, v) for v in (y, z)]
                rows.append(
                    {
                        "scene": scene,
                        "encoding": enc or "mono",
                        "band": k,
                        "cross_seed": repeat(x, y, z),
                        "offset": np.mean([a for a, _ in offsets]),
                        "offset_null": np.mean([b for _, b in offsets]),
                        "offset_hits": sum(a > b for a, b in offsets),
                        "same_fraction": np.mean(
                            [
                                b.var() / max(a.var(), 1e-16)
                                for a, b in zip(changes, (y, z))
                            ]
                        ),
                    }
                )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    write(a.folder / "stats/repeat.csv", evaluate(a.folder / "run"))
