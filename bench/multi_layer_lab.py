"""G19. Several simultaneous heights over one printed background."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from active_lab import warp
from active_view import align, register
from identity_score import write
from local_plane import compare, translate
from PIL import Image
from s0 import export, nodes
from s0_fixtures import basket


def scene():
    f = basket()
    y, x = np.indices(f.z.shape)
    ids = np.zeros(x.shape, np.uint8)
    for i, name in enumerate(("rim", "handle", "red", "front", "opening", "green"), 1):
        (cx, cy), _ = f.probes[name]
        ids[(x - cx) ** 2 + (y - cy) ** 2 <= 12**2] = i
    return f.rgb, ids


def capture(rgb, depth, vertical, noise):
    if vertical:
        rgb = np.ascontiguousarray(rgb.swapaxes(0, 1))
        depth = depth.T
    pair = []
    for sign in (-1, 1):
        b = rgb.copy()
        for d in np.unique(depth[depth > 0]):
            m = translate((depth == d).astype("uint8"), sign * int(d)) > 0
            b[m] = translate(rgb, sign * int(d))[m]
        mat = np.float32([[1, 0, sign * 4], [0, 1, 0]])
        obs = warp(b, mat)
        obs = np.clip(
            obs.astype(float)
            + np.random.default_rng(625 + sign + 6 * vertical).normal(
                0, noise, obs.shape
            ),
            0,
            255,
        ).astype("uint8")
        estimate = register(rgb, obs)
        if estimate is None:
            raise ValueError("No plane registration")
        pair.append(align(obs, estimate))
    return rgb, pair, vertical


def layers(views):
    # A separate displacement competes at each point. Demand support
    # from both sides of at least one axis to suppress occlusion ghosts.
    best = np.zeros(views[0][0].shape[:2], "f")
    result = best.copy()
    for d in range(1, 13):
        energies = []
        for ref, pair, vertical in views:
            a = ref.astype("f")
            votes = []
            for sign, b in zip((-1, 1), pair, strict=True):
                improvement = abs(a - b) - abs(translate(a, sign * d) - b)
                e = translate(improvement.mean(axis=2), -sign * d)
                votes.append(e.T if vertical else e)
            energies.append(np.minimum(*votes))
        gain = np.maximum.reduce(energies)
        weight = cv.blur(gain, (5, 5))
        take = (weight > best) & (weight > 3) & (gain > 0)
        best[take] = weight[take]
        result[take] = d
    result[:16] = result[-16:] = 0
    result[:, :16] = result[:, -16:] = 0
    return cv.medianBlur(result, 3)


def run(out):
    rgb, ids = scene()
    node = nodes()
    rows = []
    Image.fromarray(rgb).save(out / "multi-source.png")
    for trial in range(3):
        truth = np.array([0, *np.roll([2, 5, 8] * 2, trial)], "uint8")[ids]
        for noise in (0, 6):
            views = [capture(rgb, truth, v, noise) for v in [False, True]]
            for arm, h in [
                ("g17", compare(views, np.arange(13))[1]),
                ("local", layers(views)),
            ]:
                for i in range(7):
                    mask = ids == i
                    rows.append(
                        {
                            "trial": trial,
                            "noise": noise,
                            "arm": arm,
                            "region": i,
                            "shift": truth[mask][0],
                            "area": int(mask.sum()),
                            "detected": int(np.count_nonzero(h[mask])),
                            "exact": int(np.sum(h[mask] == truth[mask])),
                            "median": float(np.median(h[mask])),
                        }
                    )
                if trial == 0:
                    export(node, out / f"multi-{arm}-{noise}", (1 - h / 12).astype("f"))
        if trial == 0:
            export(node, out / "multi-truth", (1 - truth / 12).astype("f"))
    write(out / "layers.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
