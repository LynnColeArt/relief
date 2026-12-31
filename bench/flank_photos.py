"""G61. Paired depth-only transfer to oblique mountain photographs."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from depth_response import check_graph
from depth_sky import ridge
from diffusion_score import gray
from fixed_diffusion import SEEDS, execute, sample_graph
from flank_lab import estimate
from peak_lab import PROMPTS, outline
from ridge_photos import boundary
from s0 import nodes
from transfer_lab import save
from volume_lab import axis, read, spectral

ARMS = ("axis", "near", "owned", "axiscolor", "nearcolor", "ownedcolor")


def workflow(scene, h, seed, arms=ARMS):
    w = {}
    refs = {}
    for i, key in enumerate(arms, 1):
        w[str(i)] = {
            "class_type": "LoadImage",
            "inputs": {"image": f"{scene}-{key}.png"},
        }
        refs[key] = [str(i), 0]
    sample_graph(w, scene, seed, arms, refs, PROMPTS[scene], 512, h)
    check_graph(w, {f"{scene}-{k}.png" for k in arms})
    return w


def prepare(root, out):
    node = nodes()
    for scene in PROMPTS:
        if scene == "field":
            rgb = read(root / "g/input/field.png")
            y = ridge(gray(root / "g38/src/field-original.png"))
        else:
            rgb = read(root / "g42/src" / f"{scene}.jpg")
            y = outline(rgb)
        h = len(rgb)
        top = boundary(rgb, y)
        if top is None:
            top = np.full(len(y), h)
        row = np.arange(h)[:, None]
        gap = np.minimum(row - y, top - row)
        fade = np.sin(np.pi / 2 * np.clip((gap - 3) / 12, 0, 1)) ** 2
        maps, *_ = estimate(rgb, gap > 3)
        base = axis(y, h)
        np.savez(out / f"{scene}.npz", y=y, top=top)
        for k in ARMS[:3]:
            z = base if k == "axis" else base + 0.038 * fade * np.tanh(maps[k] / 1.5)
            assert np.allclose(z[gap <= 3], base[gap <= 3])
            save(out / f"{scene}-{k}.png", z)
            spectral(node, z, out / f"{scene}-{k}color.png")
        print(scene, h, round(float(fade.mean()), 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    prepare(a.root, a.out)
    if a.server:
        for seed in SEEDS:
            for scene in PROMPTS:
                h = cv.imread(str(a.out / f"{scene}-axis.png")).shape[0]
                execute(a.server, workflow(scene, h, seed), a.out)
