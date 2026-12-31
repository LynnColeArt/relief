"""Stress the fixed light prior and test whether dark channels are identifiable."""

import argparse
from pathlib import Path

import numpy as np
from basin_data import dual_tiles, reference
from basin_eval import alignment, scores, shade
from basin_graph import network
from diffusion_score import smooth
from dual_lab import flanks, interpolate
from dual_traces import crests, drainage
from identity_score import write


def controls(src, out):
    rows = []
    for key, _, _ in dual_tiles():
        z = smooth(reference(src, key), 2)
        high = network(-z).channel
        low = network(z).channel
        measure = flanks(z, high)
        pigment = smooth(low.astype(float), 1.5)
        for name, az, ink in [
            ("south", np.pi / 2, 0),
            ("north", -np.pi / 2, 0),
            ("marked", np.pi / 2, 0.45),
            ("false", np.pi / 2, 0.45),
        ]:
            signal = shade(z / 15, az) - ink * (
                np.roll(pigment, 75, axis=1) if name == "false" else pigment
            )
            r, _ = crests(signal)
            d, _ = drainage(signal)
            v = interpolate(r, d)
            rows.append(
                dict(
                    site=key,
                    method=name,
                    ridge=alignment(r, high),
                    stream=alignment(d, low),
                    **scores(v, z),
                    **measure(v),
                )
            )
    write(out / "controls.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    controls(a.src, a.out)
