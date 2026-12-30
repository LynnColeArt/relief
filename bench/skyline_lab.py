"""G32. Paired field controls under illumination perturbations."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from channel_checks import EXTRA
from channel_lab import channels
from chroma_lab import rgb
from fixed_diffusion import SEEDS, execute
from geometry_diffusion import build
from ownership_votes import LUMA, encode
from s0 import export, nodes
from skyline import guide, register
from transfer_checks import estimate
from transfer_lab import save

ALL = SEEDS + EXTRA
LIGHTS = ("day", "dim", "side", "gamma")
MODES = ("mono", "color", "strong", "negative")


def lighting(a, name):
    x = np.linspace(0.55, 1.05, a.shape[1])[:, None]
    return {
        "day": lambda: a,
        "dim": lambda: 0.55 * a,
        "side": lambda: x * a,
        "gamma": lambda: a**1.65,
        "bright": lambda: 1.2 * a,
        "haze": lambda: 0.65 * a + 0.28,
        "reverse": lambda: x[::-1] * a,
    }[name]().clip(0, 1)


def prepare(image, out):
    node = nodes()
    source = rgb(image)
    for light in LIGHTS:
        original = np.rint(255 * lighting(source, light)).astype("uint8")
        ref = cv.resize(original, (512, 384), interpolation=cv.INTER_AREA) / 255.0
        y = ref @ LUMA
        traces = register(y)
        if traces is None:
            raise ValueError(f"No supported skyline for {light}")
        maps, weight = estimate(node, original)
        stability = 1 - np.rint(255 * (1 - weight) / 0.75) / 255
        local = channels(y, stability, maps["base"], maps["oriented"])[1]
        prefix = out / f"field-{light}"
        save(out / f"field-{light}source.png", ref)
        export(
            node,
            prefix.with_name(prefix.name + "local"),
            np.ascontiguousarray(1 - local, dtype="f"),
        )
        z = guide(local, traces)
        export(
            node,
            prefix.with_name(prefix.name + "mono"),
            np.ascontiguousarray(1 - z, dtype="f"),
        )
        depth = rgb(out / f"field-{light}mono.png")[..., 0]
        palette = rgb(out / f"field-{light}local-spectral.png")
        color = encode(depth, palette)["luma"]
        for mode in MODES[1:]:
            save(out / f"field-{light}{mode}.png", color)
        print(light, flush=True)


def generate(out, server):
    for seed in ALL:
        arms = tuple("day" + mode for mode in MODES)
        workflow = build("field", seed, 512, 384, arms)
        workflow["30"]["inputs"]["strength"] = 1.45
        workflow["15"] = {
            "class_type": "CLIPTextEncode",
            "inputs": dict(workflow["11"]["inputs"]),
        }
        workflow["15"]["inputs"]["text"] += (
            ", buildings, house, barn, roof, architecture, village"
        )
        workflow["35"]["inputs"]["negative"] = ["15", 0]
        execute(server, workflow, out)
    for seed in SEEDS:
        arms = tuple(name + "color" for name in LIGHTS[1:])
        execute(server, build("field", seed, 512, 384, arms), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    prepare(a.image, a.out)
    if a.server:
        generate(a.out, a.server)
