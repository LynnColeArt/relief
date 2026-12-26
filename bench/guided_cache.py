"""Cache the unmodified material baseline and geometry for repeated paired trials."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from material import Image, bridge, linear, portrait, prepare, project, run


def cache(key):
    root = Path(sys.argv[1])
    truth, mask, face, extent = project(root, key)
    with Image.open(
        root / "data/flame-comfy-dns-1000-v2" / (key + "-source.png")
    ) as img:
        im = img.convert("RGB")
    rgb = linear[np.asarray(im)]
    clean, m, _ = prepare(rgb, portrait(bridge(), im)[1], True, True)
    z, light = run(clean, m)
    np.savez(
        Path(sys.argv[3]) / (key + ".npz"),
        rgb=clean,
        z=z,
        m=m,
        light=light,
        truth=truth,
        mask=mask,
        face=face,
        mm=2000 * extent,
    )


if __name__ == "__main__":
    with open(sys.argv[2]) as f:
        keys = [r["key"] for r in csv.DictReader(f)]
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(cache, keys))
