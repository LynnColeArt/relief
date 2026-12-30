"""Can the branching geometry distinguish candidate regional slopes?"""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from basin_data import SITES, reference, tiles
from basin_graph import network, standard
from basin_light import integrate, orientation
from basin_outlets import plane
from basin_transfer import illumination
from diffusion_score import smooth
from identity_score import write
from scipy.stats import spearmanr


def evidence(net):
    reaches = net.channel
    outgoing = net.receiver.ravel()
    steps = np.arange(outgoing.size)
    for _ in range(48):
        steps = outgoing[steps]
    interior = net.distance == 0
    interior[:6] = interior[-6:] = False
    interior[:, :6] = interior[:, -6:] = False
    # Prefer catchments that continue through the tile and collect tributaries.
    supported = reaches & ~interior.ravel()[steps].reshape(reaches.shape)
    return np.log1p(net.rank[supported]).sum() / max(reaches.sum(), 1)


def candidates(z):
    residual = z - plane(z)
    y, x = np.indices(z.shape)
    for i in range(8):
        theta = i * np.pi / 4
        tilt = standard(x * np.cos(theta) + y * np.sin(theta))
        v = residual + 0.7 * tilt
        yield i, v, evidence(network(v))


def evaluate(src, out):
    rows = []
    for name, _, _ in tiles(extra=True):
        if name in SITES:
            continue
        rgb = cv.imread(str(src / f"{name}.jpg"))[:, :, ::-1] / 255.0
        a = illumination(rgb)
        photo = smooth(integrate(a, orientation(a, None)), 2)
        estimates = list(candidates(photo))
        ref = standard(smooth(reference(src, name), 2))
        target = plane(ref)
        for mode, trial in [
            ("photo", estimates),
            ("known_residual", list(candidates(ref))),
        ]:
            for i, v, val in trial:
                rows.append(
                    {
                        "site": name,
                        "source": mode,
                        "candidate": i,
                        "score": val,
                        "cosine": np.corrcoef(target.ravel(), plane(v).ravel())[0, 1],
                        "rho": spearmanr(
                            v[12:-12, 12:-12].ravel(), ref[12:-12, 12:-12].ravel()
                        ).statistic,
                    }
                )
        print(name, flush=True)
    write(out / "tilt.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    evaluate(args.src, args.out)
