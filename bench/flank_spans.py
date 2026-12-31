"""Require ridge and valley endpoints on a common horizontal or vertical section."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from basin_data import dual_tiles, ownership_tiles, reference
from basin_eval import scores
from basin_graph import network, standard
from diffusion_score import smooth
from dual_lab import flanks
from flank_control import profiles
from flank_lab import estimate, screened
from flank_score import accuracy, probes
from identity_score import write


def spans(r, d):
    ids = np.arange(r.size).reshape(r.shape)
    h, w = r.shape
    best = np.full(r.shape, np.inf)
    owner = np.full_like(ids, -1)
    value = np.full(r.shape, 0.5)
    for axis, size in enumerate((h, w)):
        x = np.indices(r.shape)[axis]
        stop = r | d
        lo = np.maximum.accumulate(np.where(stop, x, -1), axis=axis)
        hi = np.flip(
            np.minimum.accumulate(np.flip(np.where(stop, x, size), axis), axis=axis),
            axis,
        )
        step = w if axis == 0 else 1
        a = ids + (np.maximum(lo, 0) - x) * step
        b = ids + (np.minimum(hi, size - 1) - x) * step
        plus = d.ravel()[a] & r.ravel()[b]
        minus = r.ravel()[a] & d.ravel()[b]
        width = hi - lo
        take = (lo >= 0) & (hi < size) & (width > 0) & (width < best) & (plus ^ minus)
        u = np.where(plus, x - lo, hi - x) / np.maximum(width, 1)
        best[take] = width[take]
        owner[take] = np.where(plus, a, b)[take]
        value[take] = (u**2 * (3 - 2 * u))[take]
    value[r] = 1
    value[d] = 0
    owner[d] = ids[d]
    return owner, value


def run(root):
    results = []
    for split, src, tiles in [
        ("repeat", root / "g54", dual_tiles()),
        ("fresh", root / "g58/data", ownership_tiles()),
    ]:
        for key, _, _ in tiles:
            rgb = cv.imread(str(src / (key + ".jpg")))[:, :, ::-1] / 255.0
            maps, r, d, near, *_ = estimate(rgb)
            owner, value = spans(r, d)
            good = owner >= 0
            fit = maps["local"] + 0.4 * standard(screened(value))
            z = smooth(reference(src, key), 2)
            water = network(z)
            high = network(-z).channel
            p, t, _ = probes(z, high, water)
            valid = good.ravel()[p].all(1)
            for method, choice, field in [
                ("nearest", near, maps["near"]),
                ("span", owner, fit),
            ]:
                side, pair = (
                    accuracy(choice, p[valid], t[valid])
                    if valid.any()
                    else (np.nan, np.nan)
                )
                results.append(
                    dict(
                        split=split,
                        site=key,
                        method=method,
                        coverage=valid.mean(),
                        owner_side=side,
                        pair=pair,
                        **scores(field, z),
                        **flanks(z, high)(field),
                    )
                )
    write(root / "g58/stats/spans.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for k in (0, 12, 24, 36):
        z, r, d, left = profiles(k)
        owner, value = spans(r, d)
        use = ~(r | d)
        print(
            k,
            ((owner % 129 == 0) == left)[use].mean(),
            np.mean((screened(value) - z) ** 2) ** 0.5,
        )
    run(p.parse_args().root)
