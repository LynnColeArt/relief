"""G20. First-view camera planning with matched flat and raised trials."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from active_view import (
    align,
    choose,
    decide,
    directions,
    observe,
    register,
    sensitivity,
    templates,
)
from identity_score import write
from PIL import Image
from s0_fixtures import basket

DEPTHS = np.array([2, 4, 6, 8])
CENTER = (64, 64)


def warp(im, mat):
    return cv.warpAffine(im, mat, im.shape[1::-1], borderMode=cv.BORDER_REFLECT)


def render(ref, d, action, noise, seed, travel=1):
    """Shift a foreground layer over an identical backing print."""
    y, x = np.indices(ref.shape[:2])
    alpha = ((x - CENTER[0]) ** 2 + (y - CENTER[1]) ** 2 <= 64).astype("f")
    delta = -d * action * travel
    mat = np.column_stack((np.eye(2), delta))
    moved = warp(ref.astype("f") * alpha[..., None], mat)
    scene = moved + ref * (1 - warp(alpha, mat)[..., None])
    # Known motion for synthesis only. Registration receives images.
    camera = cv.getRotationMatrix2D(CENTER, 0.45, 1.002)
    camera[:, 2] -= 4 * action * travel
    obs = warp(scene, camera)
    obs += np.random.default_rng(seed).normal(0, noise, obs.shape)
    return np.rint(obs.clip(0, 255)).astype("uint8"), camera


def patches(root):
    f = basket()
    for name, ((x, y), _) in f.probes.items():
        tile = cv.getRectSubPix(f.rgb, (128, 128), (x - 0.5, y - 0.5))
        yield name, tile
    for name in ("apples", "field", "library", "bust"):
        with Image.open(root / f"{name}-source.png") as im:
            a = np.array(im.convert("RGB"))
        for i, (x, y) in enumerate(
            ((0.25, 0.35), (0.5, 0.5), (0.72, 0.65), (0.45, 0.24))
        ):
            yield (
                f"{name}-{i}",
                cv.getRectSubPix(a, (128, 128), (x * a.shape[1], y * a.shape[0])),
            )


def run(root, out):
    actions = directions()
    rows = []
    choices = []
    for scene, ref in patches(root):
        model = templates(ref, CENTER, actions, DEPTHS)
        energy = sensitivity(model)
        pick = choose(energy)
        for k, e in enumerate(energy):
            choices.append(
                dict(
                    scene=scene,
                    angle=45 * k,
                    pick=int(k == pick),
                    weakest=np.sqrt(e.min()),
                    **{f"d{d}": np.sqrt(v) for d, v in zip(DEPTHS, e)},
                )
            )
        for d in (0, 2, 4, 6, 8):
            for seed in range(3):
                for k, action in enumerate(actions):
                    obs, mat = render(ref, d, action, 6, 4000 + seed)
                    estimated = register(ref, obs)
                    for mode, m in [("known", mat), ("automatic", estimated)]:
                        cost = None if m is None else observe(model[k], align(obs, m))
                        state, index = decide([cost])
                        rows.append(
                            {
                                "scene": scene,
                                "shift": d,
                                "seed": seed,
                                "angle": k * 45,
                                "pick": int(k == pick),
                                "mode": mode,
                                "registered": int(m is not None),
                                "state": state,
                                "estimate": "" if index is None else DEPTHS[index],
                            }
                        )
    write(out / "choices.csv", choices)
    write(out / "decisions.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args.root, args.out)
