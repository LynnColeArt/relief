"""G36. Use depth alone to place scene phrases in an empty-latent workflow."""

import argparse
from pathlib import Path

import numpy as np
from depth_sky import graph, ridge
from diffusion_score import gray, smooth
from fixed_diffusion import execute
from skyline_lab import ALL
from transfer_lab import save

PHRASES = (
    "vast open pale blue sky with scattered soft white clouds, daylight",
    "distant low blue mountain range on the horizon, hazy alpine peaks",
    "green cornfield by a narrow paved road, rows of corn in sunlight",
)


def weights(z):
    y = np.arange(len(z))[:, None]
    upper = ridge(z)
    lower = np.maximum(upper + 8, (smooth(z, 4) > 0.54).argmax(0))
    sky = smooth((y < upper).astype(float), 3)
    land = smooth((y >= lower).astype(float), 3)
    return np.stack((sky, np.maximum(0, 1 - sky - land), land), axis=2)


def prepare(out, key, z):
    save(out / f"field-{key}.png", z)
    save(out / f"field-{key}-weights.png", weights(z))


def regional(seed, arms):
    w = graph(seed, arms)

    def add(i, kind, **inputs):
        w[str(i)] = {"class_type": kind, "inputs": inputs}
        return [str(i), 0]

    prompts = [
        add(
            100 + i,
            "CLIPTextEncode",
            clip=["8", 1],
            text=t + ", photograph, natural lighting, sharp focus",
        )
        for i, t in enumerate(PHRASES)
    ]
    for index, key in enumerate(arms):
        if key == "phrases":
            positive = add(
                110,
                "CLIPTextEncode",
                clip=["8", 1],
                text=", ".join(PHRASES) + ", photograph, natural lighting, sharp focus",
            )
        else:
            start = 120 + index * 10
            mask = add(start, "LoadImage", image=f"field-{key}-weights.png")
            positive = None
            for i, channel in enumerate(("red", "green", "blue")):
                plane = add(start + 1 + i, "ImageToMask", image=mask, channel=channel)
                part = add(
                    start + 4 + i,
                    "ConditioningSetMask",
                    conditioning=prompts[i],
                    mask=plane,
                    strength=1.0,
                    set_cond_area="default",
                )
                positive = (
                    part
                    if positive is None
                    else add(
                        start + 6 + i,
                        "ConditioningCombine",
                        conditioning_1=positive,
                        conditioning_2=part,
                    )
                )
        w[str(20 + index * 5)]["inputs"]["positive"] = positive
    return w


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    z = gray(a.out / "field-original.png")
    save(a.out / "field-phrases.png", z)
    prepare(a.out, "regions", z)
    prepare(a.out, "moved", gray(a.out / "field-up.png"))
    if a.server:
        for seed in ALL:
            execute(a.server, regional(seed, ("phrases", "regions", "moved")), a.out)
