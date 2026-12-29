"""Check composition after replacing G5 depth with G8 signed local ownership."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
from fixed_diffusion import SEEDS
from geometry_diffusion import SCENES, run
from ownership_votes import encode
from PIL import Image


def prepare(source, folder):
    folder.mkdir(exist_ok=True, parents=True)
    for scene in SCENES:
        copyfile(source / f"{scene}-source.png", folder / f"{scene}-source.png")
        copyfile(source / f"{scene}-patch_signed.png", folder / f"{scene}-owned.png")
        with Image.open(source / f"{scene}-patch_signed.png") as im:
            depth = np.array(im) / 255
        with Image.open(source / f"{scene}-patch_signed-spectral.png") as im:
            color = np.array(im) / 255
        rgb = encode(depth, color)["luma"]
        Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(
            folder / f"{scene}-ownedcolor.png"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    prepare(args.source, args.folder)
    run(
        args.folder,
        args.server,
        ("owned", "ownedcolor"),
        seeds=SEEDS,
        report="combined.csv",
    )
