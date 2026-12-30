"""G53. Suppress pigment variation and test branch evidence on new tiles."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from basin_data import reference, tiles
from basin_eval import scores, topology
from basin_graph import network, reconstruct, standard
from basin_light import hypotheses, integrate, orientation
from diffusion_score import smooth
from identity_score import write
from scipy.ndimage import distance_transform_edt


def illumination(rgb):
    # Regress a smooth chromaticity trend out of log brightness. A gray
    # pigment and a shadow with neutral illumination remain ambiguous.
    log = np.log(0.04 + rgb)
    mean = log.mean(2)
    u = log[:, :, 0] - log[:, :, 1]
    v = log[:, :, 2] - log[:, :, 1]
    design = np.stack([np.ones_like(u), u, v, u * v, u * u, v * v], axis=-1)
    a = design.reshape(-1, 6)
    p = np.linalg.solve(a.T @ a + 0.5 * np.eye(6), a.T @ mean.ravel())
    return mean - 0.75 * (design @ p)


def extract(rgb):
    gray = cv.cvtColor(np.rint(rgb * 255).astype(np.uint8), cv.COLOR_RGB2GRAY) / 255.0
    initial = hypotheses(gray)
    signal = illumination(rgb)
    photo = integrate(signal, orientation(signal, None))
    # Use a southern illumination prior at low spatial frequencies.
    fine = 0.5 * (photo + initial["global"])
    base = standard(smooth(initial["south"], 13) + fine - smooth(fine, 13))
    net = network(smooth(base, 2))
    other = network(smooth(photo, 2))
    graph = reconstruct(net)
    if not graph:
        raise ValueError("No drainage reaches")
    # Confidence requires a nearby channel under an alternate appearance
    # model. Downweight ranks at unsupported branches and internal sinks.
    agree = net.channel & (distance_transform_edt(~other.channel) <= 3)
    interior_end = net.channel & (net.distance == 0)
    interior_end[:6] = interior_end[-6:] = False
    interior_end[:, :6] = interior_end[:, -6:] = False
    confidence = smooth(agree.astype(float), 10) / np.maximum(
        0.001, smooth(net.channel.astype(float), 10)
    )
    confidence *= np.minimum(1, distance_transform_edt(~interior_end) / 24)
    partial = graph["lines"] + 0.35 * (graph["full"] - graph["lines"]) * confidence
    maps = {
        **initial,
        "chroma": photo,
        "multiscale": base,
        "lines": graph["lines"],
        "connected": graph["full"],
        "partial": partial,
        "fused": base + 0.35 * partial,
    }
    return maps, net


def evaluate(src, out):
    rows = []
    for name, _, _ in tiles(extra=True):
        if not name.endswith(("c", "d")):
            continue
        rgb = cv.imread(str(src / f"{name}.jpg"))[:, :, ::-1] / 255.0
        maps, net = extract(rgb)
        z = smooth(reference(src, name), 2)
        target = network(z)
        for key, v in maps.items():
            found = net if key == "multiscale" else network(smooth(v, 2))
            rows.append(
                {"site": name, "method": key, **scores(v, z), **topology(found, target)}
            )
    write(out / "transfer.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    evaluate(args.src, args.out)
