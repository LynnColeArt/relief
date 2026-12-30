"""G15. Known plane registration, unknown displacement, paired flat negatives."""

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
        crop = f.rgb[cy - 44 : cy + 44, cx - 44 : cx + 44].copy()
        y, x = np.indices(crop.shape[:2])
        disk = (x - 44) ** 2 + (y - 44) ** 2 <= 64
        for d in (0, 0.125, 0.25, 0.5, 0.75, 1, 2, 4, 8):
            mask = disk & (d > 0)
            for noise in (0, 6):
                for seed in range(5 if noise else 1):
                    views = [
                        observe(crop, mask, d, noise, v, 1000 + seed, layered=True)
                        for v in (False, True)
                    ]
                    h, other = compare(views, np.arange(0, 9.125, 0.125))
                    rows.append(
                        dict(
                            piece=name,
                            noise=noise,
                            seed=seed,
                            shift=d,
                            **measure(h, mask, d),
                            **{
                                "fallback_" + k: v
                                for k, v in measure(other, mask, d).items()
                            },
                        )
                    )
    write(out / "subpixel.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
