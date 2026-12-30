"""G33. External image-to-image diagnostic with a matched source-only control."""

import argparse
from pathlib import Path

from fixed_diffusion import SEEDS, execute, sample_graph
from geometry_diffusion import SCENES
from skyline_lab import ALL, LIGHTS


def paired(light, seed):
    controls = {light + "plain": None, light + "guided": ["1", 0]}
    workflow = sample_graph(
        {}, "field", seed, tuple(controls), controls, SCENES["field"], 512, 384
    )
    for i, suffix in enumerate(("shade", "source"), 1):
        workflow[str(i)] = {
            "class_type": "LoadImage",
            "inputs": {"image": f"field-{light}{suffix}.png"},
        }
    workflow["12"] = {
        "class_type": "VAEEncode",
        "inputs": {"pixels": ["2", 0], "vae": ["8", 2]},
    }
    for n in workflow.values():
        if n["class_type"] == "KSampler":
            n["inputs"]["denoise"] = 0.54
    return workflow


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--server", required=True)
    a = p.parse_args()
    for light in LIGHTS:
        for seed in ALL if light == "day" else SEEDS:
            execute(a.server, paired(light, seed), a.out)
