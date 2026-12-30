"""G17. Measure boundary recovery using the observed destination of a raised layer."""

import argparse
from pathlib import Path

import numpy as np
from identity_score import write
from local_plane import refine, solve
from local_plane_lab import measure, observe
from s0 import export, nodes
from s0_fixtures import basket


def run(out):
    f = basket()
    y, x = np.indices(f.z.shape)
    rows = []
    node = nodes()
    for label, ((cx, cy), _) in f.probes.items():
        for radius in (8, 16, 32, 64):
            mask = (x - cx) ** 2 + (y - cy) ** 2 <= radius**2
            for noise in (0, 6):
                views = [observe(f.rgb, mask, 8, noise, v, 17) for v in (False, True)]
                h = solve(views, np.arange(13))
                for arm, depth in [
                    ("seed", h),
                    ("projected", refine(h, views, confirm=False)),
                    ("confirmed", refine(h, views)),
                ]:
                    rows.append(
                        dict(
                            piece=label,
                            radius=radius,
                            noise=noise,
                            arm=arm,
                            **measure(depth, mask, 8),
                        )
                    )
                    if label == "rim" and radius == 8:
                        export(
                            node, out / f"{arm}-{noise}", (1 - depth / 12).astype("f")
                        )
    write(out / "reprojection.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
