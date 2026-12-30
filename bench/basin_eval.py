"""G50, G52. Hold out heights until after single-photo reconstruction."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from basin_data import SITES, reference, tiles
from basin_graph import network, reconstruct, standard
from basin_light import hypotheses, integrate
from diffusion_score import smooth
from identity_score import write
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

INNER = np.s_[12:-12, 12:-12]


def scores(z, truth):
    a = z[INNER]
    b = truth[INNER]
    dy, dx = np.gradient(smooth(a, 2))
    ty, tx = np.gradient(smooth(b, 2))
    slope = (dy * ty + dx * tx) / np.maximum(1e-8, np.hypot(dy, dx) * np.hypot(ty, tx))
    return {
        "rho": spearmanr(a.ravel(), b.ravel()).statistic,
        "direction": slope.mean(),
        "relief": np.corrcoef((a - smooth(a, 15)).ravel(), (b - smooth(b, 15)).ravel())[
            0, 1
        ],
    }


def alignment(a, b):
    a, b = a[INNER], b[INNER]
    if not a.any() or not b.any():
        return 0.0
    precision = (distance_transform_edt(~b)[a] <= 3).mean()
    recall = (distance_transform_edt(~a)[b] <= 3).mean()
    return 2 * precision * recall / max(precision + recall, 1e-10)


def junctions(a, b):
    x, y = np.argwhere(a[INNER]), np.argwhere(b[INNER])
    if not len(x) or not len(y):
        return 0.0
    edges = cKDTree(x).sparse_distance_matrix(cKDTree(y), 5, output_type="coo_matrix")
    n = (maximum_bipartite_matching(edges.tocsr()) >= 0).sum()
    return 2 * n / (len(x) + len(y))


def topology(a, b):
    return {
        "channels": alignment(a.channel, b.channel),
        "forks": junctions(a.junction, b.junction),
        "basins": alignment(a.divide, b.divide),
    }


def shade(z, angle):
    dy, dx = np.gradient(z)
    return (-dx * np.cos(angle) - dy * np.sin(angle) + 0.8) / np.sqrt(1 + dx**2 + dy**2)


def evaluate(src, out):
    out.mkdir(exist_ok=True, parents=True)
    maps, graphs, lights = [], [], []
    for key, _, _ in tiles():
        tag = {"site": key, "split": "dev" if key in SITES else "test"}
        # Compute before opening the reference tile. No terrain metadata in the solver.
        image = cv.imread(str(src / f"{key}.jpg"), 0) / 255.0
        predicted = hypotheses(image)
        graph = network(smooth(predicted["local"], 2))
        derived = reconstruct(graph)
        terrain = smooth(reference(src, key), 2)
        target = network(terrain)
        known = reconstruct(target)
        for name, z in predicted.items():
            maps.append({**tag, "method": name, **scores(z, terrain)})
        for prefix, d in [("photo", derived), ("known", known)]:
            for name, z in d.items():
                maps.append(
                    {**tag, "method": prefix + "_" + name, **scores(z, terrain)}
                )
        maps.append(
            {
                **tag,
                "method": "fused",
                **scores(standard(predicted["local"]) + 0.4 * derived["full"], terrain),
            }
        )
        for name, net in [
            ("local", graph),
            ("reverse", network(-smooth(predicted["local"], 2))),
            ("shift", network(np.roll(smooth(predicted["local"], 2), 75, axis=1))),
        ]:
            graphs.append(
                {
                    **tag,
                    "method": name,
                    "detected": net.junction[INNER].sum(),
                    "target": target.junction[INNER].sum(),
                    **topology(net, target),
                }
            )
        # Render separately from real elevation for controlled light tests.
        x = np.linspace(-1, 1, image.shape[1])
        for kind, angle in [
            ("fixed", 1.0),
            ("mixed", np.pi / 2 + 0.95 * np.tanh(5 * x)),
        ]:
            lum = shade(terrain / 15.0, angle)
            for name, v in {**hypotheses(lum), "given": integrate(lum, angle)}.items():
                lights.append(
                    {**tag, "light": kind, "method": name, **scores(v, terrain)}
                )
        print(key, flush=True)
    for name, rows in [("height", maps), ("network", graphs), ("light", lights)]:
        write(out / (name + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    evaluate(a.src, a.out)
