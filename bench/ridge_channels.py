"""Exploratory two-scale separation of broad tilt and narrow channels."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from diffusion_score import smooth
from identity_score import write
from ridge_controls import cases, channels, render
from ridge_flow import flow
from ridge_lab import SKEWS, corr, normals
from volume_lab import axis_front
from volume_shape import bend, interior


def low(a):
    return cv.GaussianBlur(a, (0, 0), 19, sigmaY=6)


def separate(a, y):
    h, w = a.shape
    mask = interior(y, h)
    base = axis_front(y, h)
    x = np.linspace(-1, 1, w)
    m = mask[::4, ::4]
    # Normalize blurred irradiance by available mountain support.
    weight = low(mask.astype(float))

    def filtered(v):
        return low(v * mask) / np.maximum(weight, 0.01)

    obs = filtered(a)
    light = np.linalg.lstsq(normals(base)[::4, ::4][m], obs[::4, ::4][m], rcond=None)[0]

    def eval_shape(s):
        z = base * (1 + x * s)
        pred = filtered(normals(z) @ light)
        return corr(obs[::4, ::4][m], pred[::4, ::4][m])

    scores = np.array([eval_shape(s) for s in SKEWS])
    skew = SKEWS[scores.argmax()]
    z = base * (1 + x * skew)
    n = normals(z)
    shading = n @ light
    # Linearized response to horizontal slope. Suppress ill-conditioned
    # orientations. Integration has an arbitrary constant on each row.
    residual = (a - shading) * mask
    response = n[:, :, 2] * (shading * n[:, :, 0] - light[0])
    slope = residual * response / (response**2 + 0.035)
    displacement = np.cumsum(slope, axis=1) / h
    narrow = smooth(displacement, 3) - low(displacement)
    narrow *= smooth(mask.astype(float), 5)
    # A broad band of repetitive cuts is also consistent with painted texture.
    fit = float(scores.max())
    accepted = fit > 0.91 and abs(light[0]) > 0.20 and np.std(narrow[mask]) < 0.009
    return base, z, narrow, fit, accepted


def evaluate(out, seed):
    records = []
    for i, y, skew, body in cases(seed):
        if skew == 0:
            continue
        h, w = body.shape
        mask = interior(y, h)
        for variant in ("side", "gully", "paint", "split", "frontal", "reverse_gully"):
            t = channels(body) if "gully" in variant else body
            a = render(t, y, "reverse" if variant == "reverse_gully" else variant)
            base, z, narrow, fit, accepted = separate(a, y)
            rec = {
                "case": i,
                "skew": skew,
                "variant": variant,
                "fit": fit,
                "accepted": int(accepted),
                "amplitude": np.std(narrow[mask]),
            }
            row = int(y.max()) + 12
            starts = np.linspace(42, w - 42, 33)
            ref = flow(t, starts, row)
            for key, v in (
                ("prior", base),
                ("broad", z),
                ("detail", z + narrow),
                ("safe", z + narrow if accepted else base),
            ):
                v = v * (t[mask].sum() / v[mask].sum())
                rec[key + "_error"] = np.std((v - t)[mask]) / np.std(t[mask])
                rec[key + "_bend"] = bend(v - t, mask, t)
                rec[key + "_path"] = abs(flow(v, starts, row) - ref).mean()
            records.append(rec)
        print(i, flush=True)
    write(out, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=9342)
    a = p.parse_args()
    evaluate(a.out, a.seed)
