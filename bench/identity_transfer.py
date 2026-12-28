"""Localize appearance loss and test explicit RGB transfer after sampling."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from identity_lab import PROMPTS, SEEDS, byte, execute, workflow
from identity_score import corr, hp, patch, sheet, write


def roundtrip(scene):
    graph = workflow(scene, SEEDS[0], [])
    graph = {
        "8": graph["8"],
        "1": {
            "class_type": "LoadImage",
            "inputs": {"image": f"{scene}-appearance.png"},
        },
        "2": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["1", 0], "vae": ["8", 2]},
        },
        "3": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["2", 0], "vae": ["8", 2]},
        },
        "4": {
            "class_type": "SaveImage",
            "inputs": {"images": ["3", 0], "filename_prefix": f"identity/{scene}-vae"},
        },
    }
    return graph


def transfer(render, appearance, evidence):
    """Transfer stable bands in registered RGB. No depth or latent changes."""
    w = (1 - evidence)[..., None]
    return render + w * (hp(appearance) - hp(render))


def run(out, server):
    folder = out / "run"
    rows = []
    for scene in PROMPTS:
        if server:
            execute(server, roundtrip(scene), folder)
        roi = patch(scene)

        def load(name, scene=scene):
            return cv.imread(str(folder / f"{scene}-{name}.png")).astype("f") / 255

        appearance = load("appearance")
        evidence = load("evidence")[..., 0]
        source = load("source")
        for seed in SEEDS:
            render = load(f"appearance-{seed}")
            result = byte(transfer(render, appearance, evidence))
            cv.imwrite(str(folder / f"{scene}-transfer-{seed}.png"), result)
            for name, frame in [
                ("input", appearance),
                ("vae", load("vae")),
                ("sampled", render),
                ("transfer", result.astype("f") / 255),
            ]:
                a, b = [
                    hp(cv.cvtColor(x, cv.COLOR_BGR2GRAY))[roi] for x in (source, frame)
                ]
                rows.append(
                    {"scene": scene, "seed": seed, "stage": name, "mark": corr(a, b)}
                )
    write(out / "transfer.csv", rows)
    for seed in SEEDS:
        sheet(
            folder,
            out / f"transfer-{seed}.jpg",
            {
                "source": "Original",
                "appearance": "Filtered + RGB",
                "ungated": "Full + RGB",
                "transfer": "RGB after sampling",
            },
            seed,
            True,
        )
    for scene in PROMPTS:
        print(
            scene,
            *[
                round(
                    float(
                        np.mean(
                            [
                                r["mark"]
                                for r in rows
                                if r["scene"] == scene and r["stage"] == stage
                            ]
                        )
                    ),
                    3,
                )
                for stage in ("input", "vae", "sampled", "transfer")
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    run(args.out, args.server)
