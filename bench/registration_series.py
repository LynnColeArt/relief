"""G78–80. Evaluate one frozen 1024 donor against two compositions per scene."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from chroma_lab import rgb
from geometry_diffusion import SCENES
from identity_score import write
from locking_lab import ENC, SEEDS
from locking_score import Reference, anchor_name, free_name
from ownership_votes import LUMA
from registration_edges import variants
from registration_score import Profiles
from resolution_score import resize
from transfer_lab import save


def case(job):
    root, scene, enc, seed = job
    cv.setNumThreads(1)
    ref = Reference(root, scene)
    out = root / "g78/run"
    anchor = rgb(root / "g74/run" / anchor_name(scene, enc, seed))
    donor = rgb(root / "g70/run" / free_name(scene, enc))
    big = resize(anchor, ref.large)
    profiles = Profiles(big @ LUMA)
    rows = []
    prefix = f"{scene}-{enc}-{seed}"
    if seed == SEEDS[0]:
        save(out / f"{scene}-{enc}-donor.png", donor)
    for name, z in variants(big, donor):
        p = out / f"{prefix}-{name}.png"
        save(p, z)
        image = rgb(p)
        y = image @ LUMA
        metrics = ref.metrics(anchor, image)
        counts = profiles.measure(y)
        rows.append(
            dict(scene=scene, encoding=enc, seed=seed, arm=name, **counts, **metrics)
        )
        if scene == "library":
            kept, extra = profiles.flags(y)
            np.savez_compressed(
                out / f"{prefix}-{name}.npz", xy=profiles.xy, kept=kept, extra=extra
            )
    write(out / f"{prefix}.csv", rows)
    print(prefix, flush=True)
    return rows


def run(root, workers):
    out = root / "g78/run"
    out.mkdir(exist_ok=True, parents=True)
    jobs = [(root, s, c, seed) for s in SCENES for seed in SEEDS for c in ENC]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        rows = [r for batch in executor.map(case, jobs) for r in batch]
    write(out.parent / "series.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.root, args.workers)
