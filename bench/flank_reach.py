"""Exploratory ownership test allowing a displaced outlet on the same reach."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from basin_data import dual_tiles, ownership_tiles, reference
from basin_eval import scores
from basin_graph import network, standard
from basin_light import integrate, orientation
from basin_transfer import illumination
from diffusion_score import smooth
from dual_lab import flanks
from dual_traces import crests
from flank_lab import estimate, proximity, route, screened, section
from flank_score import probes, separation
from identity_score import write


def reaches(water, limit=16):
    nxt = water.receiver.ravel()
    paths = [np.arange(nxt.size)]
    for _ in range(limit):
        paths.append(nxt[paths[-1]])
    return np.stack(paths, 1)


def common(paths, a, b):
    # Two paths that merge must pass through the shorter path's last sample.
    p, q = paths[a], paths[b]
    return (p == q[..., -1:]).any(-1) | (q == p[..., -1:]).any(-1)


def followup(root):
    rows = []
    for split, src, tiles in [
        ("repeat", root / "g54", dual_tiles()),
        ("fresh", root / "g58/data", ownership_tiles()),
    ]:
        for key, _, _ in tiles:
            rgb = cv.imread(str(src / (key + ".jpg")))[:, :, ::-1] / 255.0
            maps, _r, d, near, owned, _ = estimate(rgb)
            signal = illumination(rgb)
            broad = integrate(signal, orientation(signal, None))
            fixed = crests(signal)[0]
            kept = d & (broad < smooth(broad, 6))
            v, guard = route(kept, fixed, broad)
            a, _ = route(fixed, kept, -broad)
            candidate = broad + 0.4 * standard(screened(section(a, v)))
            z = smooth(reference(src, key), 2)
            water = network(z)
            high = network(-z).channel
            p, t, _ = probes(z, high, water)
            paths = reaches(water)
            distinct = ~common(paths, t[:, 0], t[:, 1])
            dist, snap = proximity(water.channel)
            measure = flanks(z, high)
            for method, owner, detected, field in [
                ("nearest", near, d, maps["near"]),
                ("owned", owned, d, maps["owned"]),
                ("guard", guard, kept, candidate),
                ("baseline", near, d, broad),
            ]:
                pred = owner.ravel()[p]
                close = (pred >= 0) & (separation(pred, t, z.shape[1]) <= 5)
                available = proximity(detected)[0].ravel()[t] <= 5
                match = (
                    (pred >= 0)
                    & (dist.ravel()[pred] <= 3)
                    & common(paths, snap.ravel()[pred], t)
                )
                rows.append(
                    dict(
                        split=split,
                        site=key,
                        method=method,
                        possible=available.mean(),
                        possible_pair=available.all(1).mean(),
                        strict=close.all(1).mean(),
                        distinct=distinct.sum(),
                        reach=match[distinct].mean(),
                        reach_pair=match[distinct].all(1).mean(),
                        **scores(field, z),
                        **measure(field),
                    )
                )
        write(root / "g58/stats/reach.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    followup(p.parse_args().root)
