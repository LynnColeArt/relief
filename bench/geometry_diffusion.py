"""Paired ControlNet comparison with no sampler feedback into geometry."""

import argparse
from pathlib import Path

import numpy as np
from diffusion_score import gray, score
from fixed_diffusion import SEEDS, execute, sample_graph
from identity_score import write
from PIL import Image

SCENES = {
    "library": "central perspective of a long library hall lined with bookshelves, vaulted wooden ceiling",
    "apples": "a wicker basket with a curved handle filled with red apples on grass",
    "bust": "a white marble Roman bust against a plain gray studio background",
    "field": "green cornfield by a road with mountains and white clouds in blue sky",
}
ARMS = (
    "natural",
    "matched",
    "joint",
    "joint-spectral",
    "protected",
    "protected-spectral",
)


def build(name, seed, w, h, arms=ARMS):
    controls = {arm: [str(i), 0] for i, arm in enumerate(arms, 1)}
    workflow = {
        key: {"class_type": "LoadImage", "inputs": {"image": f"{name}-{arm}.png"}}
        for arm, (key, _) in controls.items()
    }
    return sample_graph(
        workflow,
        name,
        seed,
        arms,
        controls,
        SCENES[name],
        8 * round(w / 8),
        8 * round(h / 8),
    )


def run(folder, server, arms=ARMS, *, seeds=SEEDS[:2], report="diffusion.csv"):
    rows = []
    for name in SCENES:
        source = gray(folder / f"{name}-source.png")
        h, w = source.shape
        for seed in seeds:
            workflow = build(name, seed, w, h, arms)
            if server:
                execute(server, workflow, folder)
            for arm in arms:
                with Image.open(folder / f"{name}-{arm}-{seed}.png") as im:
                    sample = np.asarray(im.convert("L").resize((w, h)), dtype="f") / 255
                rows.append(
                    dict(scene=name, seed=seed, arm=arm, **score(source, sample))
                )
    write(folder / report, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--server")
    p.add_argument(
        "--arms", nargs="+", default=ARMS, help="prepared control map suffixes"
    )
    args = p.parse_args()
    run(args.folder, args.server, args.arms)
