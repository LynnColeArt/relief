"""Exploratory G25 follow-up. Can local orientation protect structured relief?"""

import argparse
from pathlib import Path

import numpy as np
from chroma_lab import rgb
from fixed_diffusion import SEEDS
from geometry_diffusion import SCENES
from geometry_diffusion import run as generate
from ownership_votes import encode
from s0 import export, nodes
from transfer_lab import appearance, save
from transfer_maps import protect
from transfer_regions import measure


def run(root):
    node = nodes()
    for scene in SCENES:
        base, adaptive = [
            rgb(root / f"{scene}-{key}.png")[..., 0] for key in ("base", "adaptive")
        ]
        z = protect(base, adaptive)
        export(node, root / f"{scene}-oriented", np.ascontiguousarray(1 - z, dtype="f"))
        mono = rgb(root / f"{scene}-oriented.png")[..., 0]
        spectrum = rgb(root / f"{scene}-oriented-spectral.png")
        save(root / f"{scene}-orientedcolor.png", encode(mono, spectrum)["luma"])
    measure(root, ("oriented",), "oriented.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--server")
    p.add_argument("--rescore", action="store_true")
    a = p.parse_args()
    if not a.rescore:
        run(a.root)
    if a.server or a.rescore:
        arms = ("oriented", "orientedcolor")
        generate(a.root, a.server, arms, seeds=SEEDS, report="oriented-composition.csv")
        appearance(a.root, arms, "oriented-appearance.csv")
