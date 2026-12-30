"""Separate sky chroma from terrain chroma on the Fuji duplication case."""

import argparse
from pathlib import Path

import numpy as np
from chroma_lab import rgb
from diffusion_score import smooth
from fixed_diffusion import SEEDS, execute
from transfer_lab import save
from volume_lab import graph


def swap(mono, color, y):
    w = smooth((np.arange(len(mono))[:, None] >= y).astype(float), 1.3)[..., None]
    return mono + w * (color - mono), color - w * (color - mono)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    y = np.loadtxt(a.folder / "fuji.txt", dtype=int)
    mono = rgb(a.folder / "fuji-flow.png")
    color = rgb(a.folder / "fuji-color.png")
    arms = ["land", "sky"]
    for name, control in zip(arms, swap(mono, color, y)):
        save(a.folder / f"fuji-{name}.png", control)
    if a.server:
        for seed in reversed(SEEDS):
            execute(a.server, graph("fuji", len(mono), seed, arms), a.folder)
