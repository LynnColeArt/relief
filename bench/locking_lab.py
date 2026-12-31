"""G74–77. Refine generated 512 compositions without any photographic latent."""

import argparse
import shutil
from itertools import product
from pathlib import Path

import numpy as np
from bandwidth_lab import full
from fixed_diffusion import execute, sample_graph
from geometry_diffusion import SCENES
from observable import inputs, maps, octaves
from resolution_lab import SEED
from s0 import nodes
from scipy.fft import dctn, idctn

SIZES = (1024, 768, 1536)
SEEDS = (SEED, 1701)
ENC = ("mono", "color")
STEPS = {"light": 4, "lock": 8, "strong": 12, "staged": 8}


def shape_at(shape, size):
    return tuple(8 * round(n * size / (8 * max(shape))) for n in shape)


def sample(a, shape):
    return np.sqrt(np.prod(shape) / a.size) * idctn(
        dctn(a, norm="ortho"), s=shape, norm="ortho"
    )


def conditions(node, root, scene, size):
    a, base = inputs(root, scene)
    shape = shape_at(base.shape, size)
    z = full(node, a, base)
    fields = {f"d{size}": sample(z, shape)}
    if size == 1024:
        b = octaves(z - base)
        fields["wide"] = sample(z - b[2] - b[4] - b[8], shape)
    maps(node, root / "g74/run", scene, fields)
    return shape


def jobs():
    for size, seed, scene, enc in product(SIZES, SEEDS, SCENES, ENC):
        yield scene, enc, seed, size


def modes(seed, size):
    return tuple(STEPS) if seed == SEED and size == 1024 else ("lock",)


def graph(scene, enc, seed, size, shape):
    suffix = "color" if enc == "color" else ""
    key = f"{scene}-{enc}-{size}"
    arms = modes(seed, size)
    g = {}

    def add(idx, kind, **args):
        g[str(idx)] = {"class_type": kind, "inputs": args}

    add(1, "LoadImage", image=f"{scene}-d{size}{suffix}.png")
    add(2, "LoadImage", image=f"{scene}-anchor{suffix}-{seed}.png")
    add(
        3,
        "ImageScale",
        image=["2", 0],
        upscale_method="bicubic",
        width=shape[1],
        height=shape[0],
        crop="disabled",
    )
    add(4, "VAEEncode", pixels=["3", 0], vae=["8", 2])
    sample_graph(
        g,
        key,
        seed,
        arms,
        {a: ["1", 0] for a in arms},
        SCENES[scene],
        shape[1],
        shape[0],
    )
    del g["12"]
    if "staged" in arms:
        add(5, "LoadImage", image=f"{scene}-wide{suffix}.png")
        add(6, "ControlNetApplyAdvanced", **(g["20"]["inputs"] | {"image": ["5", 0]}))
    for i, arm in enumerate(arms):
        idx = 21 + 5 * i
        del g[str(idx + 3)]  # Only save final renders.
        args = g[str(idx)]["inputs"].copy()
        del args["denoise"], args["seed"]
        args.update(
            noise_seed=seed,
            add_noise="enable",
            start_at_step=20 - STEPS[arm],
            end_at_step=20,
            return_with_leftover_noise="disable",
            latent_image=["4", 0],
        )
        if arm == "staged":
            add(
                7,
                "KSamplerAdvanced",
                **(
                    args
                    | {
                        "positive": ["6", 0],
                        "negative": ["6", 1],
                        "end_at_step": 16,
                        "return_with_leftover_noise": "enable",
                    }
                ),
            )
            args.update(latent_image=["7", 0], start_at_step=16, add_noise="disable")
        add(idx, "KSamplerAdvanced", **args)
    return g


def run(root, server):
    out = root / "g74/run"
    out.mkdir(parents=True, exist_ok=True)
    node = nodes()
    shapes = {}
    for scene, enc, seed, size in jobs():
        if (scene, size) not in shapes:
            shapes[scene, size] = conditions(node, root, scene, size)
        suffix = "color" if enc == "color" else ""
        shutil.copyfile(
            root / "g66/run" / f"{scene}-uniform{suffix}-{seed}.png",
            out / f"{scene}-anchor{suffix}-{seed}.png",
        )
        workflow = graph(scene, enc, seed, size, shapes[scene, size])
        saved = [
            n["inputs"]["filename_prefix"].split("/")[-1] + ".png"
            for n in workflow.values()
            if n["class_type"] == "SaveImage"
        ]
        if server and not all((out / name).exists() for name in saved):
            print(scene, enc, seed, size, flush=True)
            execute(server, workflow, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    run(args.root, args.server)
