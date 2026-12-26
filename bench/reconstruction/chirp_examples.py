"""Archive a single complete trajectory per mixed-condition panel."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from chirp import run
from chirp_trials import scene
from dense import OUT


def example(job):
    strength, sd = job
    z, image, depth, _ = scene(0, "mixed", strength, sd)
    path = list(run(image, sd, depth.__getitem__, trace=True))
    fields = np.stack([field - field.mean() for field, *_ in path])
    return {
        "strength": strength,
        "noise": sd,
        "image": image.ravel().round(5).tolist(),
        "truth": (z - z.mean()).round(5).tolist(),
        "fits": fields.round(5).tolist(),
        "r2": [1 - (field - z).var() / z.var() for field in fields],
        "sites": [int(p[-1]) for p in path[1:]],
    }


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        jobs = [
            (strength, sd) for strength in [0, 1, 2, 4] for sd in [0.005, 0.02, 0.03]
        ]
        (OUT / "chirp-examples.json").write_text(
            json.dumps(list(pool.map(example, jobs)), separators=(",", ":"))
        )
