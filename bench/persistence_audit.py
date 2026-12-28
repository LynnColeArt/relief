"""Independently replay each input and check embedded ComfyUI graph parameters."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from material_tracking import discover, layers, read_depths
from persistence import ARMS, SEEDS, TRACK, batch, byte, load, observe
from PIL import Image


def audit(folder):
    depths = read_depths(folder)
    _, poses = discover(depths)
    domains = [layers(a) for a in depths]
    count = 0
    for seed in SEEDS:
        for mode in (*ARMS, "estimated", "trust", "enrolled"):
            estimated = mode in ("estimated", "trust")
            start = 2 if mode == "enrolled" else 0
            history = [load(folder, f"{seed}-2-latest" if start else "initial")]
            for t in range(1 + start, len(TRACK)):
                name = f"{seed}-{t}-{mode}"
                with Image.open(folder / (name + ".png")) as im:
                    prompt = json.loads(im.info["prompt"])
                    for k, node in batch(seed, t, [mode]).items():
                        if (
                            prompt[k]["inputs"] != node["inputs"]
                            or prompt[k]["class_type"] != node["class_type"]
                        ):
                            raise ValueError((name, k))
                values, mask, origin = observe(
                    history,
                    t - start,
                    mode,
                    (poses if estimated else TRACK)[start:],
                    domains if estimated else None,
                )
                origin[origin >= 0] += start
                for kind, data in [
                    ("input", byte(values)),
                    ("noise", byte(1 - mask)),
                    ("origin", (origin + 1).astype("uint8")),
                ]:
                    if not np.array_equal(
                        data, cv.imread(str(folder / f"{name}-{kind}.png"), -1)
                    ):
                        raise ValueError((name, kind))
                history.append(load(folder, name))
                count += 1
    print(count, "verified samples")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    audit(p.parse_args().folder)
