"""G52 follow-up. Test whether false sinks or broad tilt break stream topology."""

import argparse
from heapq import heappop, heappush
from pathlib import Path

import cv2 as cv
import numpy as np
from basin_data import SITES, reference, tiles
from basin_eval import scores, topology
from basin_graph import network, reconstruct, standard
from basin_light import integrate, orientation
from basin_transfer import illumination
from diffusion_score import smooth
from identity_score import write


def drain(z):
    """Priority flood from every border pixel, minimally inclining filled flats."""
    h, w = z.shape
    surface = z.astype(float).copy()
    seen = np.ones(z.shape, dtype=bool)
    seen[1:-1, 1:-1] = False
    queue = []
    for y, x in zip(*np.where(seen)):
        heappush(queue, (surface[y, x], int(y), int(x)))
    while queue:
        level, y, x = heappop(queue)
        for j in range(max(1, y - 1), min(h - 1, y + 2)):
            for i in range(max(1, x - 1), min(w - 1, x + 2)):
                if seen[j, i]:
                    continue
                seen[j, i] = True
                if surface[j, i] <= level:
                    surface[j, i] = np.nextafter(level, np.inf)
                heappush(queue, (surface[j, i], j, i))
    return surface


def plane(z):
    y, x = np.indices(z.shape)
    a = np.stack((x - x.mean(), y - y.mean()), axis=-1).astype(float)
    return a @ np.linalg.lstsq(a.reshape(-1, 2), z.ravel(), rcond=None)[0]


def compare(src, out):
    rows = []
    for key, _, _ in tiles(extra=True):
        if key in SITES:
            continue
        rgb = cv.imread(str(src / f"{key}.jpg"))[:, :, ::-1] / 255.0
        lum = illumination(rgb)
        initial = smooth(integrate(lum, orientation(lum, None)), 2)
        fixed = drain(initial)
        z = standard(smooth(reference(src, key), 2))
        target = network(z)
        # The last two probes deliberately use reference information.
        field = initial - plane(initial) + plane(z)
        for method, h in (
            ("raw", initial),
            ("filled", fixed),
            ("given_tilt", field),
            ("detrended_reference", z - plane(z)),
        ):
            net = network(h)
            g = reconstruct(net)
            receiver = net.receiver.ravel()
            start = np.arange(h.size)
            for _ in range(16):
                start = receiver[start]
            valid = net.channel.ravel() & (start != np.arange(h.size))
            falls = z.ravel()[valid] > z.ravel()[start[valid]]
            rows.append(
                {
                    "site": key,
                    "method": method,
                    "sinks": (net.distance[1:-1, 1:-1] == 0).sum(),
                    "fall": falls.mean(),
                    "changed": (initial != fixed).mean(),
                    "rho": scores(h, z)["rho"],
                    "lines": scores(g["lines"], z)["rho"],
                    "full": scores(g["full"], z)["rho"],
                    **topology(net, target),
                }
            )
        print(key, flush=True)
    write(out / "outlets.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    compare(args.src, args.out)
