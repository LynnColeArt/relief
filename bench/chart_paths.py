"""Follow alternate noncrossing gradient paths to evaluate watershed assignments."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from basin_data import coordinate_tiles, ownership_tiles, reference
from basin_graph import network
from basin_transfer import illumination
from diffusion_score import smooth
from dual_traces import crests, drainage
from flank_lab import proximity
from flank_score import probes, separation
from identity_score import write
from scipy.ndimage import map_coordinates
from terrain_chart import bridge, harmonic, select


def follow(u, d, points, ratio):
    """Midpoint integration in pixel space. Abstain at unresolved boundaries."""
    dy, dx = np.gradient(u)
    gradient = np.stack((-dy, -ratio * dx))
    distance, nearest = proximity(d)
    out = np.full(points.shape, -1, int)
    pos = np.stack(np.unravel_index(points.ravel(), u.shape)).astype(float)
    active = np.arange(pos.shape[1])

    def direction(p):
        g = np.stack([map_coordinates(t, p, order=1, mode="nearest") for t in gradient])
        return g / np.maximum(np.linalg.norm(g, axis=0), 1e-8)

    for _ in range(100):
        if not len(active):
            break
        i, j = np.rint(pos).astype(int)
        hit = distance[i, j] <= 1
        out.ravel()[active[hit]] = nearest[i[hit], j[hit]]
        q = pos[:, ~hit]
        step = direction(q + 0.35 * direction(q))
        q += 0.7 * step
        keep = (
            (q >= -1e-9).all(0)
            & (q <= (np.array(u.shape) - 1 + 1e-9)[:, None]).all(0)
            & (np.linalg.norm(step, axis=0) > 0.1)
        )
        active = active[~hit][keep]
        pos = q[:, keep]
    return out


def run(root):
    rows = []
    for split, src, tiles in [
        ("fresh", root / "g62/data", coordinate_tiles()),
        ("repeat", root / "g58/data", ownership_tiles()),
    ]:
        for key, _, _ in tiles:
            rgb = cv.imread(str(src / (key + ".jpg")))[:, :, ::-1] / 255.0
            r = crests(illumination(rgb))[0]
            d = drainage(rgb.mean(2))[0]
            ratio, _ = select(r, d)
            fixed = bridge(r, d)
            z = smooth(reference(src, key), 2)
            water = network(z)
            high = network(-z).channel
            points, targets, _ = probes(z, high, water)
            choices = {"nearest": proximity(d)[1].ravel()[points]}
            for k in (1.0, 0.25, 4.0):
                choices[str(k)] = follow(harmonic(fixed, d, k), d, points, k)
            choices["selected"] = choices[str(ratio)]
            candidates = np.stack([choices[str(k)] for k in (1.0, 0.25, 4.0)])
            agree = (candidates >= 0).all(0) & (
                separation(candidates, choices["1.0"], z.shape[1]) <= 3
            ).all(0)
            choices["consensus"] = np.where(agree, choices["1.0"], -1)
            choices["known"] = follow(
                harmonic(high, water.channel), water.channel, points, 1.0
            )
            for method, pred in choices.items():
                ok = (pred >= 0) & (separation(pred, targets, z.shape[1]) <= 5)
                both = (pred >= 0).all(1)
                rows.append(
                    {
                        "split": split,
                        "site": key,
                        "method": method,
                        "probes": len(points),
                        "coverage": both.mean(),
                        "side": ok.mean(),
                        "pair": ok.all(1).mean(),
                        "conditional": ok[both].all(1).mean() if both.any() else np.nan,
                    }
                )
    write(root / "g62/stats/paths.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
