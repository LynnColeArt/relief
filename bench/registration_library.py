"""Library sensitivity checks and a shelf-only detail measurement."""

import argparse
import csv
from pathlib import Path

import numpy as np
from bandwidth_lab import native_input
from chroma_lab import rgb
from diffusion_score import alignment
from identity_score import write
from locking_score import anchor_name
from observable_score import luma
from ownership_votes import LUMA
from registration_score import Profiles
from resolution_score import resize


def run(root):
    folder = root / "g78"
    rows = []
    ref = native_input(root, "library", (768, 1024)) @ LUMA
    y, x = np.indices(ref.shape)
    # Exposed shelves on the sides of the hall. Never input to registration.
    shelves = ((x < 86) | (x > 938)) & (y > 210) & (y < 618)
    with (folder / "series.csv").open() as f:
        cases = [r for r in csv.DictReader(f) if r["scene"] == "library"]
    previous = None
    for r in cases:
        seed, enc = r["seed"], r["encoding"]
        if (seed, enc) != previous:
            anchor = rgb(root / "g74/run" / anchor_name("library", enc, seed))
            p = Profiles(resize(anchor, ref.shape) @ LUMA)
            previous = (seed, enc)
        arm = r["arm"]
        z = luma(folder / "run" / f"library-{enc}-{seed}-{arm}.png")
        sample = p.profile(z)
        center = sample[:, 15:20].max(1) / p.main
        extra = p.secondary(sample) / p.main
        shelf = alignment(ref, z, 0.9, 2, shelves)
        for t in (0.45, 0.55, 0.65):
            keep = center >= t
            rows.append(
                {
                    "seed": seed,
                    "encoding": enc,
                    "arm": arm,
                    "threshold": t,
                    "clean": np.mean(keep & (extra < t)),
                    "doubled": np.mean(keep & (extra >= t)),
                    "lost": np.mean(~keep),
                    "parallel": np.mean(extra >= t),
                    "shelf_f1": shelf,
                }
            )
            if t == 0.55:
                assert int((keep & (extra >= t)).sum()) == int(r["doubled"])
    write(folder / "library.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
