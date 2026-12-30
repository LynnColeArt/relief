"""G37. Separate sky offset from mountain contrast and test a new seed panel."""

import argparse
from pathlib import Path

import numpy as np
from depth_sky import graph, remap
from diffusion_score import gray
from fixed_diffusion import SEEDS, execute
from skyline_lab import ALL
from transfer_lab import save

EXTRA = (77023, 82109, 93001)


def prepare(previous, out):
    z = gray(out / "field-original.png")
    save(out / "field-offset.png", np.clip(z - 0.16, 0, 1))
    save(
        out / "field-far.png",
        np.interp(z, [0, 0.22, 0.46, 0.6, 1], [0, 0.015, 0.10, 0.6, 1]),
    )
    save(out / "field-lift.png", remap(gray(out / "field-up.png")))
    for light in ("dim", "side", "gamma"):
        save(
            out / f"field-{light}.png", remap(gray(previous / f"field-{light}gray.png"))
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    prepare(a.previous, a.out)
    if a.server:
        for seed in ALL:
            execute(a.server, graph(seed, ("offset", "far", "lift")), a.out)
        for seed in EXTRA:
            execute(a.server, graph(seed, ("original", "range")), a.out)
        for seed in SEEDS:
            execute(a.server, graph(seed, ("dim", "side", "gamma")), a.out)
