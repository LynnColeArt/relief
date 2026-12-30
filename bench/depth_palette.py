"""Check whether the remapped depth still controls the ridge in spectral color."""

import argparse
from pathlib import Path

import numpy as np
from chroma_lab import rgb
from depth_sky import graph
from fixed_diffusion import execute
from ownership_votes import encode
from s0 import nodes
from skyline_lab import ALL
from transfer_lab import save


def prepare(out):
    depth = rgb(out / "field-range.png")[..., 0]
    distance = np.ascontiguousarray(1 - depth, dtype="f")
    palette = np.empty((*distance.shape, 3), np.uint8)
    nodes()._spectral(distance.size, distance, palette)
    save(out / "field-spectral.png", encode(depth, palette / 255.0)["luma"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    prepare(a.out)
    if a.server:
        for seed in ALL:
            execute(a.server, graph(seed, ("spectral",)), a.out)
