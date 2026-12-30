"""G33. Keep G28 sky shading while substituting the connected ridge."""

import argparse
from pathlib import Path

import numpy as np
from channel_lab import strata
from chroma_lab import rgb
from diffusion_score import smooth
from fixed_diffusion import SEEDS, execute
from geometry_diffusion import build
from ownership_votes import LUMA, encode
from skyline import register
from skyline_lab import ALL, LIGHTS
from transfer_lab import save


def shaded(local, ridge, front):
    row = np.arange(len(local))[:, None]
    sky = smooth((row < ridge).astype(float), 1.5)
    far = smooth((row < front).astype(float), 3)
    return (local + far * (0.34 - 0.24 * sky - 0.82 * smooth(local, 6))).clip(0, 1)


def prepare(out):
    for light in LIGHTS:
        y = rgb(out / f"field-{light}source.png") @ LUMA
        ridge, front = register(y)
        previous = strata(y)
        if previous is not None:
            front = previous[1]
        local = rgb(out / f"field-{light}local.png")[..., 0]
        z = shaded(local, ridge, front)
        save(out / f"field-{light}gray.png", z)
        mono = rgb(out / f"field-{light}gray.png")[..., 0]
        palette = rgb(out / f"field-{light}local-spectral.png")
        color = encode(mono, palette)["luma"]
        save(out / f"field-{light}shade.png", color)
        save(out / f"field-{light}avoid.png", color)


def generate(out, server):
    for seed in ALL:
        arms = ("dayshade", "dayavoid", "daygray")
        w = build("field", seed, 512, 384, arms)
        w["15"] = {"class_type": "CLIPTextEncode", "inputs": dict(w["11"]["inputs"])}
        w["15"]["inputs"]["text"] += (
            ", buildings, house, barn, roof, architecture, village"
        )
        w["25"]["inputs"]["negative"] = ["15", 0]
        execute(server, w, out)
    for seed in SEEDS:
        arms = tuple(light + "shade" for light in LIGHTS[1:])
        execute(server, build("field", seed, 512, 384, arms), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    prepare(a.out)
    if a.server:
        generate(a.out, a.server)
