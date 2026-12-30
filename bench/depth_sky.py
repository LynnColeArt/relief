"""G34–35. Probe the generator with interventions on the saved depth alone."""

import argparse
from pathlib import Path

import numpy as np
from diffusion_score import gray, smooth
from fixed_diffusion import execute, sample_graph
from geometry_diffusion import SCENES
from skyline import path
from skyline_lab import ALL
from transfer_lab import save


def ridge(z):
    return path(30 * np.gradient(smooth(z, 2), axis=0))


def remap(z):
    """White-near display curve. Compress distant relief and expand near relief."""
    return np.interp(z, [0, 0.22, 0.46, 0.6, 0.82, 1], [0, 0.015, 0.10, 0.32, 0.95, 1])


def controls(z):
    y = np.arange(len(z))[:, None]
    r = ridge(z)

    def step(offset):
        return smooth((y >= r + offset).astype(float), 1.5)

    # G33 has a 0.24 skyline jump. Cancel or relocate it without moving
    # the boundary between field and mountain, clouds, or foreground.
    residual = z - 0.24 * step(0)
    return {
        "original": z,
        "up": np.clip(residual + 0.24 * step(-48), 0, 1),
        "erase": np.clip(residual, 0, 1),
        "range": remap(z),
    }


def graph(seed, arms):
    workflow = {}
    refs = {}
    for i, a in enumerate(arms, 1):
        if a == "text":
            refs[a] = None
            continue
        workflow[str(i)] = {
            "class_type": "LoadImage",
            "inputs": {"image": f"field-{a}.png"},
        }
        refs[a] = [str(i), 0]
    return sample_graph(workflow, "field", seed, arms, refs, SCENES["field"], 512, 384)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    maps = controls(gray(a.previous / "field-daygray.png"))
    for key, z in maps.items():
        save(a.out / f"field-{key}.png", z)
    if a.server:
        for seed in ALL:
            execute(a.server, graph(seed, (*maps, "text")), a.out)
