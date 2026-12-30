"""G38–41. Estimate landscape controls and probe peak retention."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from depth_sky import remap, ridge
from diffusion_score import gray, smooth
from fixed_diffusion import SEEDS, execute, sample_graph
from geometry_diffusion import SCENES
from ownership_votes import encode
from s0 import nodes
from transfer_lab import save

PROMPTS = {
    "field": SCENES["field"],
    "cime": "rock towers in the Italian Dolomites, snowy scree, cloudy sky",
    "fuji": "distant snow capped volcanic mountain, blue foothills, clear sky",
    "horn": "steep snowy alpine mountain, glaciers, blue sky",
    "sisters": "snowy rocky mountain summits, dark foothills, blue sky",
}
ARMS = ("fixed", "auto", "guard", "color")


def outline(a):
    # A steep cliff can traverse several rows in a single column.
    score = np.zeros(a.shape[:2])
    for s in (1, 3, 7):
        dy = np.gradient(smooth(a, s), axis=0)
        score += np.minimum(s * np.linalg.norm(dy, axis=2), 0.24)
    texture = np.linalg.norm(a - smooth(a, 2), axis=2)
    score -= 0.09 * np.cumsum(np.minimum(texture, 0.10), axis=0)
    h, w = score.shape
    offsets = np.arange(-5, 6)
    cost = score[:, 0]
    back = np.zeros((h, w), np.int8)
    for x in range(1, w):
        options = np.lib.stride_tricks.sliding_window_view(
            np.pad(cost, 5, constant_values=-np.inf), 11
        ) - 0.035 * abs(offsets)
        back[:, x] = offsets[options.argmax(1)]
        cost = options.max(1) + score[:, x]
    y = np.empty(w, int)
    y[-1] = cost.argmax()
    for x in range(w - 1, 0, -1):
        y[x - 1] = y[x] + back[y[x], x]
    return y


def terrain(a, y):
    # Relative depth hypothesis for open views. A shared slope keeps
    # adjacent peaks on the same plane at equal image heights.
    row = np.arange(len(a))[:, None]
    land = smooth((row >= y).astype(float), 1.2)
    ramp = np.maximum(0, (row - np.median(y)) / (len(a) - np.median(y)))
    luma = a.mean(axis=2)
    detail = smooth(luma, 2) - smooth(luma, 12)
    return np.clip(0.15 + land * (0.28 + 0.37 * ramp + 0.1 * detail), 0, 1)


def calibrate(z, y):
    """Anchor sky, upper terrain and foreground from robust depth samples."""
    row = np.arange(len(z))[:, None]
    sky = z[row < y - 4]
    rock = z[(row >= y + 4) & (row < y + 18)]
    near = z[-len(z) // 5 :]
    if min(sky.size, rock.size) < z.shape[1]:
        raise ValueError("Insufficient sky or terrain")
    knots = np.array(
        [0, np.quantile(sky, 0.95), np.median(rock), np.quantile(near, 0.95), 1]
    )
    if np.any(np.diff(knots) < 0.01):
        raise ValueError("Unresolved depth bands")
    return np.interp(z, knots, [0, 0.015, 0.10, 0.90, 1]), knots


def mass(y, h):
    # Smooth distance inside the terrain independently of the sharp outline.
    row = np.arange(h)[:, None]
    land = (row >= y).astype(np.uint8)
    distance = cv.distanceTransform(land, cv.DIST_L2, 5)
    broad = smooth(distance, 18)
    depth = 0.10 + 0.49 * broad / h + 0.22 * (row / h) ** 3
    return 0.015 + smooth(land.astype(float), 1.3) * (depth - 0.015)


def slope(y, h):
    row = np.arange(h)[:, None]
    t = np.clip((row - y) / (h - y), 0, 1)
    return smooth(0.015 + (row >= y) * (0.085 + 0.83 * t**1.65), 1.6)


def prepare(src, out):
    node = nodes()

    def spectral(mono_path, target):
        mono = gray(mono_path)
        distance = np.ascontiguousarray(1 - mono, dtype="f")
        palette = np.empty((*mono.shape, 3), np.uint8)
        node._spectral(mono.size, distance, palette)
        save(target, encode(mono, palette / 255.0)["luma"])

    out.mkdir(parents=True, exist_ok=True)
    for scene in PROMPTS:
        if scene == "field":
            z = gray(src / "field-original.png")
            y = ridge(z)
        else:
            photo = cv.imread(str(src / f"{scene}.jpg"))
            h, w = photo.shape[:2]
            a = (
                cv.resize(
                    photo, (512, round(h / w * 64) * 8), interpolation=cv.INTER_AREA
                )[:, :, ::-1].astype(np.float64)
                / 255.0
            )
            y = outline(a)
            z = terrain(a, y)
        auto, knots = calibrate(z, y)
        print(scene, knots, flush=True)
        np.savetxt(out / f"{scene}.txt", y, fmt="%d")
        save(out / f"{scene}-fixed.png", remap(z))
        save(out / f"{scene}-auto.png", auto)
        spectral(out / f"{scene}-auto.png", out / f"{scene}-color.png")
        if scene != "field":
            shifted = 0.25 + 0.6 * z
            save(out / f"{scene}-shift.png", remap(shifted))
            save(out / f"{scene}-recal.png", calibrate(shifted, y)[0])
            save(out / f"{scene}-slope.png", slope(y, len(z)))
            save(out / f"{scene}-mass.png", mass(y, len(z)))
            spectral(out / f"{scene}-mass.png", out / f"{scene}-tint.png")


def arms_for(scene, seed):
    if scene == "field":
        return ARMS
    return (
        ARMS
        + ("slope", "mass", "tint", "clear")
        + (("shift", "recal") if seed == SEEDS[0] else ())
    )


def workflow(scene, seed, h, arms=ARMS):
    w = {}
    refs = {}
    for i, arm in enumerate(arms, 1):
        if arm in ("guard", "clear"):
            refs[arm] = refs["auto" if arm == "guard" else "mass"]
            continue
        w[str(i)] = {
            "class_type": "LoadImage",
            "inputs": {"image": f"{scene}-{arm}.png"},
        }
        refs[arm] = [str(i), 0]
    sample_graph(w, scene, seed, arms, refs, PROMPTS[scene], 512, h)
    for key in ("guard", "clear"):
        if key not in arms:
            continue
        w["15"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["8", 1],
                "text": w["11"]["inputs"]["text"]
                + ", trees, forest, houses, buildings, rooftops, architecture",
            },
        }
        w[str(20 + 5 * arms.index(key))]["inputs"]["negative"] = ["15", 0]
    return w


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    prepare(a.src, a.out)
    if a.server:
        for seed in SEEDS:
            for scene in PROMPTS:
                h = len(gray(a.out / f"{scene}-auto.png"))
                arms = arms_for(scene, seed)
                for group in (arms[:4], arms[4:]):
                    if group:
                        execute(a.server, workflow(scene, seed, h, group), a.out)
