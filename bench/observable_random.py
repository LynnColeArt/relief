"""G66 follow-up. Reverse five equal-power noise bands at fixed noise seed."""

import argparse
from pathlib import Path

import numpy as np
from fixed_diffusion import SEEDS
from geometry_diffusion import SCENES
from identity_score import write
from observable import BANDS, generate, inputs, maps, normalize, octaves
from observable_score import luma, projection
from s0 import nodes
from terrain_chart import natural

ARMS = ("plus", "minus", "pluscolor", "minuscolor")


PAIRED = ("raise", "lower", "raisecolor", "lowercolor")


def random_pattern(shape, seed):
    noise = np.random.default_rng(seed).standard_normal(shape)
    return sum(normalize(b, 0.01) for b in octaves(noise).values())


def run(root, server, photographic=False):
    arms = PAIRED if photographic else ARMS
    plus, minus = arms[:2]
    out = root / "g66/run"
    node = nodes()
    seed = SEEDS[-1]
    rows = []
    for i, scene in enumerate(SCENES):
        a, base = inputs(root, scene)
        if photographic:
            pattern = sum(
                normalize(b, 0.01) for b in octaves(natural(node, a)).values()
            )
        else:
            pattern = random_pattern(base.shape, 6690 + i)
        maps(node, out, scene, {plus: base + pattern, minus: base - pattern})
        if server:
            generate(out, server, scene, seed, arms)
        for enc in ("", "color"):

            def change(s, scene=scene, enc=enc):
                return (
                    luma(out / f"{scene}-{plus}{enc}{s}.png")
                    - luma(out / f"{scene}-{minus}{enc}{s}.png")
                ) / 2

            x = octaves(change(""))
            y = octaves(change(f"-{seed}"))
            for k in BANDS:
                rows.append(
                    dict(
                        scene=scene,
                        encoding=enc or "mono",
                        band=k,
                        input_rms=x[k].std(),
                        same_band=y[k].std(),
                        **projection(x[k], y[k]),
                    )
                )
    write(
        out.parent / ("stats/paired.csv" if photographic else "stats/random.csv"), rows
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--server")
    p.add_argument("--photographic", action="store_true")
    args = p.parse_args()
    run(args.root, args.server, args.photographic)
