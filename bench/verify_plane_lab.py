"""Stress G17 with fresh noise, flat controls and a second occlusion model."""

import argparse
from pathlib import Path

import numpy as np
from identity_score import write
from local_plane import compare
from local_plane_lab import measure, observe
from s0_fixtures import basket


def run(out):
    f = basket()
    rows = []
    for name in ("rim", "handle", "red"):
        (cx, cy), _ = f.probes[name]
        rgb = f.rgb[cy - 48 : cy + 48, cx - 48 : cx + 48].copy()
        y, x = np.indices(rgb.shape[:2])
        for renderer in ("splat", "layer"):
            for d in (0, 4, 8):
                mask = ((x - 48) ** 2 + (y - 48) ** 2 <= 64) & (d > 0)
                for seed in range(10):
                    views = [
                        observe(
                            rgb, mask, d, 6, v, 3000 + seed, layered=renderer == "layer"
                        )
                        for v in (False, True)
                    ]
                    h, other = compare(views, np.arange(13))
                    rows.append(
                        dict(
                            **{
                                "fallback_" + k: v
                                for k, v in measure(other, mask, d).items()
                            },
                            piece=name,
                            renderer=renderer,
                            shift=d,
                            seed=seed,
                            **measure(h, mask, d),
                        )
                    )
    write(out / "verify.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
