"""Matched skylines with different fronts, illumination and albedo."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from diffusion_score import smooth
from identity_score import write
from ridge_lab import deform, normals, solve
from volume_lab import axis
from volume_shape import bend, interior, synthetic


def cases(seed):
    rng = np.random.default_rng(seed)
    for i, y, kind, t in synthetic(seed):
        if kind != "parabola":
            continue
        h, w = t.shape
        row = np.arange(h)[:, None] / h
        x = np.linspace(-1, 1, w)
        # Different section exponent, blur and base from the fitted family.
        body = cv.GaussianBlur(
            t ** rng.uniform(0.85, 1.25),
            (0, 0),
            rng.uniform(13, 24),
            sigmaY=rng.uniform(30, 54),
            borderType=cv.BORDER_REPLICATE,
        )
        base = 0.06 + 0.46 * body + 0.075 * row**2
        for skew in (-0.4, 0.4, 0.0):
            yield i, y, skew, base * (1 + skew * x)


def render(z, y, variant):
    h, w = z.shape
    x = np.linspace(-1, 1, w)
    l = np.array([-0.78, -0.45, 0.65])
    if variant == "reverse":
        l[0] *= -1
    if variant == "frontal":
        l = np.array([0.0, -0.2, 1.0])
    n = normals(z)
    a = 0.14 + 0.79 * np.maximum(n @ (l / np.linalg.norm(l)), 0)
    if variant == "split":
        a[:, w // 2 :] = (a - 1.58 * n[:, :, 0] * l[0] / np.linalg.norm(l))[:, w // 2 :]
    if variant == "paint":
        a *= 0.8 + 0.17 * np.sin(27 * x + np.arange(h)[:, None] * 0.02)
    return np.where(
        np.arange(h)[:, None] < y, 0.84, np.rint(np.clip(a, 0, 1) * 255) / 255
    )


def channels(t):
    h, w = t.shape
    # Unmodelled winding channels cut through the broad cross sections.
    x = np.arange(w)
    row = np.arange(h)[:, None]
    cut = sum(
        np.exp(-0.5 * ((x - center - 14 * np.sin(0.028 * row + center)) / 10) ** 2)
        for center in (95, 240, 385)
    )
    return t - 0.018 * cut


def measure(t, y, skew, variant):
    h, w = t.shape
    mask = interior(y, h)
    if variant == "gully":
        t = channels(t)
    a = render(t, y, variant)
    r = solve(a, y)
    prior = axis(y, h)
    dx = np.gradient(smooth(t, 4), axis=1)
    truth = -np.gradient(dx, axis=1)
    active = (r.lines != 0) & (abs(truth) > np.quantile(abs(truth[mask]), 0.45))
    score = (
        (np.sign(truth[active]) == r.lines[active]).mean() if active.any() else np.nan
    )
    rec = {
        "variant": variant,
        "skew": skew,
        "status": r.status,
        **r.scores,
        "signed": score,
        "active": active.sum(),
    }
    for sign, name in ((1, "crest"), (-1, "channel")):
        subset = active & (r.lines == sign)
        rec[name] = int(subset.sum())
        rec[name + "_correct"] = int((np.sign(truth[subset]) == sign).sum())
    for key in ("prior", "tone", "line", "joint", "gate"):
        z = (
            prior
            if key == "prior"
            else r.depth
            if key == "gate"
            else deform(prior, r.scores.get(key, 0.0))
        )
        z = z - 0.015
        gain = t[mask].sum() / z[mask].sum()
        residual = gain * z - t
        rec[key + "_error"] = np.std(residual[mask]) / np.std(t[mask])
        rec[key + "_balance"] = (
            2 * abs(residual[:, w // 2 :][mask[:, w // 2 :]].sum()) / t[mask].sum()
        )
        rec[key + "_bend"] = bend(residual, mask, t)
    return rec


def evaluate(out, seed, count):
    rows = []
    for i, y, skew, t in cases(seed):
        if i >= count:
            break
        for variant in ("side", "reverse", "frontal", "paint", "split", "gully"):
            rows.append({"case": i, **measure(t, y, skew, variant)})
        print(i, flush=True)
    write(out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=8361)
    p.add_argument("--count", type=int, default=12)
    a = p.parse_args()
    evaluate(a.out, a.seed, a.count)
