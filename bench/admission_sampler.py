"""External sampler for the surface admission bench. Inputs are ordinary PNGs."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from change_evidence import project_observation
from fixed_diffusion import execute
from surface_atlas import H, W, remap, scene
from transport_lab import SEEDS, byte
from transport_protect import graph, protect
from transport_score import load

PROMPTS = {
    "neutral": "a photograph of a patterned fabric panel and a small pale stone in front of it, studio lighting",
    "cloth": "a photograph of a bright red fabric panel and a small pale stone in front of it, studio lighting",
    "stone": "a photograph of a patterned blue fabric panel and a small bright red painted stone in front of it, studio lighting",
}


def put(folder, name, image):
    if not cv.imwrite(str(folder / f"{name}.png"), byte(image)):
        raise OSError(name)


def submit(
    folder, server, name, seed, init, depth, mask, prompt="neutral", denoise=0.45
):
    key = f"{name}-{seed}"
    w = graph(seed)
    del w["93"], w["94"]
    for i, k, a in [
        ("105", "init", init),
        ("100", "depth", depth),
        ("201", "mask", mask),
    ]:
        put(folder, key + "-" + k, a)
        w[i]["inputs"]["image"] = f"{key}-{k}.png"
    w["10"]["inputs"]["text"] = PROMPTS[prompt]
    w["102"]["inputs"]["denoise"] = denoise
    w["104"]["inputs"]["filename_prefix"] = "admission/" + key
    (folder / (key + ".json")).write_text(json.dumps(w, indent=2))
    if server and not (folder / (key + ".png")).exists():
        execute(server, w, folder)


def view(rgb, known, t):
    owner, depth, uv, light, _ = scene(t)
    valid = (owner > 0) & (remap(known.astype("f"), uv) > 0.99)
    init = remap(rgb, uv)
    for label in (1, 2):
        mask = owner == label
        init[mask & ~valid] = init[mask & valid].mean(0)
    init *= light[..., None]
    init[owner == 0] = 0.35
    return init, depth, 1 - protect(init, owner, valid)


def run(folder, source, server):
    folder.mkdir(exist_ok=True, parents=True)
    if source:
        for old, new in [("frame-15", "covered"), ("initial", "prompt-source")]:
            (folder / (new + ".png")).write_bytes(
                (source / (old + ".png")).read_bytes()
            )
    # Only the covered observation enters first-appearance generation.
    rgb, known = project_observation(load(folder, "covered"), scene(15), (H, W))
    original = load(folder, "prompt-source")
    owner, depth, *_ = scene(0)
    # Explicit owner and color constraint on the same proposed edit.
    tinted = original.copy()
    tinted[owner == 2] = original[owner == 2].mean(-1, keepdims=True) * [
        0.24,
        0.24,
        1.2,
    ]
    for seed in SEEDS:
        submit(folder, server, "first", seed, *view(rgb, known, 20), denoise=0.68)
        for kind in PROMPTS:
            submit(
                folder,
                server,
                kind,
                seed,
                original,
                depth,
                np.ones_like(depth),
                kind,
                0.67,
            )
        submit(
            folder,
            server,
            "scoped",
            seed,
            original,
            depth,
            (owner == 2).astype("f"),
            "stone",
            0.67,
        )
        submit(
            folder,
            server,
            "tinted",
            seed,
            tinted,
            depth,
            (owner == 2).astype("f"),
            "stone",
            0.67,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    run(a.folder, a.source, a.server)
