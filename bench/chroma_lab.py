"""G11. Sweep chroma amplitude at fixed G8 depth, including the mono endpoint."""

import argparse
from pathlib import Path

import numpy as np
from fixed_diffusion import SEEDS
from geometry_diffusion import SCENES, run
from identity_score import write
from owner_encoding import prepare
from ownership_votes import LUMA
from PIL import Image

ARMS = ("owned", "half", "ownedcolor")


def rgb(path, size=None):
    with Image.open(path) as im:
        im = im.convert("RGB")
        return np.asarray(im.resize(size) if size else im, dtype=float) / 255


def chroma(a):
    return a - (a @ LUMA)[..., None]


def experiment(source, folder, server):
    prepare(source, folder)
    for scene in SCENES:
        mono, full = (rgb(folder / f"{scene}-{a}.png") for a in ARMS[::2])
        Image.fromarray(np.rint(127.5 * (mono + full)).astype("uint8")).save(
            folder / f"{scene}-half.png"
        )
    run(folder, server, ARMS, seeds=SEEDS, report="composition.csv")
    rows = []
    for scene in SCENES:
        ref = chroma(rgb(folder / f"{scene}-source.png"))
        mono = rgb(folder / f"{scene}-owned.png")[..., 0]
        for arm in ARMS:
            control = rgb(folder / f"{scene}-{arm}.png")
            for seed in SEEDS:
                im = rgb(folder / f"{scene}-{arm}-{seed}.png", ref.shape[1::-1])
                rows.append(
                    {
                        "scene": scene,
                        "arm": arm,
                        "seed": seed,
                        "max_luma_levels": np.max(abs(control @ LUMA - mono)) * 255,
                        "chroma_mae": np.mean(abs(chroma(im) - ref)),
                    }
                )
    write(folder / "appearance.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    experiment(a.source, a.folder, a.server)
