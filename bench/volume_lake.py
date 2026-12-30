"""Exploratory lake failure probe. Give the forest and shore separate controls."""

import argparse
from pathlib import Path

import numpy as np
from diffusion_score import smooth
from fixed_diffusion import SEEDS, execute
from transfer_lab import save
from volume_lab import graph, read, volume


def layers(a, y):
    h, w = a.shape[:2]
    row = np.arange(h)[:, None]
    # A contiguous green band below the mountain. Ignore the lake reflection
    # by locating its upper edge from sustained changes across columns.
    r, g, b = a.transpose(2, 0, 1)
    green = (smooth(g - b, 3) > 0.035) & (smooth(g - r, 3) > 0) & (row > y + 15)
    shore = np.argmax(-np.gradient(smooth(green.mean(1)[:, None], 3)[:, 0]))
    valid = green[:shore].any(0)
    if valid.mean() < 0.25:
        raise ValueError("Insufficient forest evidence")
    top = np.interp(np.arange(w), np.where(valid)[0], green[:shore].argmax(0)[valid])
    top = smooth(top[None], 5)[0]
    return top, shore


def guide(y, h, top, shore):
    row = np.arange(h)[:, None]
    base = volume(y, h)
    forest = smooth((row >= top).astype(float), 1.5)
    bank = 0.34 + 0.09 * np.clip((row - top) / np.maximum(shore - top, 1), 0, 1)
    water = 0.50 * np.maximum(row - shore, 0) / max(h - shore, 1)
    return np.clip(base * (1 - forest) + forest * bank + water, 0, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    a = read(args.src / "lake.jpg")
    y = np.loadtxt(args.folder / "lake.txt", dtype=int)
    top, shore = layers(a, y)
    print(shore, top[::64], flush=True)
    manual = np.interp(
        np.arange(512),
        [0, 60, 120, 225, 340, 460, 511],
        [210, 230, 205, 207, 179, 156, 122],
    )
    for key, t, s in (("layers", top, shore), ("marked", manual, 245)):
        save(args.folder / f"lake-{key}.png", guide(y, len(a), t, s))
    if args.server:
        for seed in SEEDS:
            execute(
                args.server,
                graph("lake", len(a), seed, ["layers", "marked"]),
                args.folder,
            )
