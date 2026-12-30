"""G24–G25. Paired external generation from monochrome and spectral controls."""

import argparse
from pathlib import Path

import numpy as np
from chroma_lab import chroma, rgb
from fixed_diffusion import SEEDS
from geometry_diffusion import SCENES, run
from identity_score import write
from ownership_votes import LUMA, encode
from PIL import Image
from s0 import export, nodes
from transfer_maps import bands, combine, hypotheses

ARMS = (
    "base",
    "basecolor",
    "adaptive",
    "adaptivecolor",
    "uniform",
    "uniformcolor",
    "gated",
)


def save(path, a):
    Image.fromarray(np.rint(255 * a).astype("uint8")).save(path)


def prepare(root, out):
    node = nodes()
    rows = []
    for scene in SCENES:
        with Image.open(root / f"{scene}.png") as im:
            source = np.array(im.convert("RGB"))
        ref, est = hypotheses(node, source)
        maps, weight = combine(est)
        Image.fromarray(ref).save(out / f"{scene}-source.png")
        save(out / f"{scene}-risk.png", (1 - weight) / 0.75)
        for arm, z in maps.items():
            export(node, out / f"{scene}-{arm}", np.ascontiguousarray(1 - z, dtype="f"))
            mono = rgb(out / f"{scene}-{arm}.png")[..., 0]
            spectral = rgb(out / f"{scene}-{arm}-spectral.png")
            color = encode(mono, spectral)["luma"]
            save(out / f"{scene}-{arm}color.png", color)
            if arm == "adaptive":
                save(
                    out / f"{scene}-gated.png",
                    mono[..., None] + weight[..., None] * (color - mono[..., None]),
                )
            low, mid, fine = bands(z)
            rows.append(
                {
                    "scene": scene,
                    "arm": arm,
                    "low_mae": abs(low - bands(maps["base"])[0]).mean(),
                    "mid_rms": np.sqrt(np.mean(mid**2)),
                    "fine_rms": np.sqrt(np.mean(fine**2)),
                    "mean_weight": weight.mean(),
                }
            )
        print(scene, flush=True)
    write(out / "maps.csv", rows)


def appearance(out, arms=ARMS, report="appearance.csv"):
    rows = []
    for scene in SCENES:
        ref = chroma(rgb(out / f"{scene}-source.png"))
        for arm in arms:
            name = "adaptive" if arm == "gated" else arm.removesuffix("color")
            depth = rgb(out / f"{scene}-{name}.png")[..., 0]
            control = rgb(out / f"{scene}-{arm}.png")
            for seed in SEEDS:
                sample = rgb(out / f"{scene}-{arm}-{seed}.png", ref.shape[1::-1])
                rows.append(
                    {
                        "scene": scene,
                        "arm": arm,
                        "seed": seed,
                        "luma_max": abs(control @ LUMA - depth).max() * 255,
                        "chroma_mae": abs(chroma(sample) - ref).mean(),
                    }
                )
    write(out / report, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--rescore", action="store_true")
    mode.add_argument("--maps-only", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if not a.rescore:
        prepare(a.root, a.out)
    if a.maps_only:
        raise SystemExit(0)
    run(a.out, a.server, ARMS, seeds=SEEDS, report="composition.csv")
    appearance(a.out)
