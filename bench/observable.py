"""G66. Matched Natural Image octave interventions on the four original photos."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from chroma_lab import rgb
from depth_response import check_graph
from diffusion_score import smooth
from fixed_diffusion import SEEDS, execute
from geometry_diffusion import SCENES, build
from s0 import nodes
from scipy.fft import dctn, idctn
from terrain_chart import natural
from transfer_lab import save
from volume_lab import spectral

BANDS = (2, 4, 8, 16, 32)
ARMS = ("base", *(f"b{k}" for k in BANDS))


def octaves(a, bands=BANDS):
    h, w = a.shape
    f = np.hypot(np.arange(h)[:, None] / (2 * h), np.arange(w)[None, :] / (2 * w))
    c = dctn(a, norm="ortho")
    return {
        k: idctn(c * ((f > 1 / (2 * k)) & (f <= 1 / k)), norm="ortho") for k in bands
    }


def normalize(a, amount=0.025):
    return a * (amount / max(a.std(), 1e-9))


def inputs(root, scene):
    prior = rgb(root / "g26/run" / f"{scene}-layers.png")[:, :, 0]
    h, w = (8 * round(i / 8) for i in prior.shape)
    a = cv.resize(
        rgb(root / "g/input" / f"{scene}.png"), (w, h), interpolation=cv.INTER_AREA
    )
    if scene == "field":
        prior = rgb(root / "g62/run/field-chart.png")[:, :, 0]
    else:
        prior = smooth(cv.resize(prior, (w, h)), 3)
    return a, 0.06 + 0.88 * prior


def maps(node, out, scene, fields):
    for k, z in fields.items():
        z = z.clip(0, 1)
        save(out / f"{scene}-{k}.png", z)
        spectral(node, z, out / f"{scene}-{k}color.png")


def generate(out, server, scene, seed, arms):
    h, w = rgb(out / f"{scene}-base.png").shape[:2]
    if all((out / f"{scene}-{a}-{seed}.png").exists() for a in arms):
        return
    workflow = build(scene, seed, w, h, arms)
    check_graph(workflow, {f"{scene}-{k}.png" for k in arms})
    print(scene, seed, arms, flush=True)
    execute(server, workflow, out)


def run(root, server):
    out = root / "g66/run"
    out.mkdir(parents=True, exist_ok=True)
    node = nodes()
    for scene in SCENES:
        a, base = inputs(root, scene)
        n = natural(node, a)
        fields = {f"b{k}": base + normalize(v) for k, v in octaves(n).items()}
        maps(node, out, scene, {"base": base, **fields})
    if server:
        for seed in SEEDS[:2]:
            for scene in SCENES:
                for enc in ("", "color"):
                    generate(out, server, scene, seed, tuple(a + enc for a in ARMS))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    run(args.root, args.server)
