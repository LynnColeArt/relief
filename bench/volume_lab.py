"""G42–45. Test smooth terrain continuation with a fixed, independent silhouette."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from diffusion_score import smooth
from fixed_diffusion import SEEDS, execute, sample_graph
from ownership_votes import encode
from peak_lab import PROMPTS, mass, outline
from s0 import nodes
from transfer_lab import save

NEW = {
    "lake": "alpine lake with forest and jagged mountains, daylight",
    "watz": "rocky alpine mountains and forest, daylight",
    "banff": "mountain town in a forested valley, daylight",
    "village": "alpine village beneath mountains, meadows and forest, daylight",
}
SCENES = {**{k: v for k, v in PROMPTS.items() if k != "field"}, **NEW}


def volume(y, h, local=True):
    """Integrate terrain occupancy from above, spreading lateral influence with depth."""
    row = np.arange(h)[:, None]
    land = (row >= y).astype(float)
    # Broad support spans multiple summits. Fine support retains local relief near saddles.
    total = np.zeros_like(land)
    for sigma, weight in ((0.055, 0.35), (0.17, 0.65)) if local else ((0.17, 1.0),):
        total += weight * np.cumsum(smooth(land, h * sigma), axis=0) / h
    t = row / h
    z = 0.10 + 0.45 * total + 0.18 * t**2
    return 0.015 + smooth(land, 1.3) * (z - 0.015)


def rounded(y, h):
    # The front of a parabolic section grows as sqrt(vertical drop).
    # Average the sections over neighboring sightlines before compositing.
    row = np.arange(h)[:, None]
    drop = (row - y) / h
    front = np.sqrt(np.maximum(0, drop))
    near = smooth(front, 0.036 * h)
    far = smooth(front, 0.19 * h)
    fade = np.exp(-6 * far**2)
    z = 0.085 + 0.39 * (near * fade + far * (1 - fade)) + 0.14 * (row / h) ** 2
    return 0.015 + smooth((drop >= 0).astype(float), 1.3) * (z - 0.015)


def axis_front(y, h, sx=0.075, sy=0.18):
    """Continuous interior extended beyond the skyline for slope estimation."""
    row = np.arange(h)[:, None]
    t = (row - y) / h
    face = np.maximum(0, t) ** 0.58
    # Repeat the foot at the frame so the slope does not reflect there.
    face = cv.GaussianBlur(
        face, (0, 0), sx * h, sigmaY=sy * h, borderType=cv.BORDER_REPLICATE
    )
    return 0.062 + 0.47 * face + 0.066 * (row / h) ** 2


def axis(y, h, sx=0.075, sy=0.18):
    land = (np.arange(h)[:, None] >= y).astype(float)
    return 0.015 + smooth(land, 1.3) * axis_front(y, h, sx, sy)


def read(path):
    a = cv.imread(str(path))
    h, w = a.shape[:2]
    return (
        cv.resize(a, (512, round(h / w * 64) * 8), interpolation=cv.INTER_AREA)[
            :, :, ::-1
        ]
        / 255.0
    )


def prepare(src, out):
    out.mkdir(exist_ok=True, parents=True)
    node = nodes()
    for scene in SCENES:
        a = read(src / f"{scene}.jpg")
        y = outline(a)
        h = len(a)
        np.savetxt(out / f"{scene}.txt", y, fmt="%d")
        flow = volume(y, h)
        for arm, z in (
            ("mass", mass(y, h)),
            ("broad", volume(y, h, False)),
            ("flow", flow),
        ):
            save(out / f"{scene}-{arm}.png", z)
        if scene != "banff":
            save(out / f"{scene}-round.png", rounded(y, h))
            directional = axis(y, h)
            save(out / f"{scene}-axis.png", directional)
            spectral(node, directional, out / f"{scene}-tint.png")
        spectral(node, flow, out / f"{scene}-color.png")


def spectral(node, z, target):
    mono = np.rint(z * 255) / 255
    distance = np.ascontiguousarray(1 - mono, dtype="f")
    palette = np.empty((*mono.shape, 3), np.uint8)
    node._spectral(mono.size, distance, palette)
    save(target, encode(mono, palette / 255.0)["luma"])


def graph(scene, h, seed, arms):
    w = {}
    refs = {}
    for i, key in enumerate(arms, 1):
        arm = "flow" if key == "strong" else key
        w[str(i)] = {
            "class_type": "LoadImage",
            "inputs": {"image": f"{scene}-{arm}.png"},
        }
        refs[key] = [str(i), 0]
    sample_graph(w, scene, seed, arms, refs, SCENES[scene], 512, h)
    if "strong" in arms:
        w[str(20 + 5 * arms.index("strong"))]["inputs"]["strength"] = 1.4
    return w


def arms_for(scene, seed):
    arms = ["flow", "color"]
    if scene in NEW:
        arms.append("mass")
    if seed == SEEDS[0] or scene in ("cime", "sisters"):
        arms.append("broad")
    if scene == "fuji":
        arms.append("strong")
    if scene != "banff":
        arms.extend(["round", "axis", "tint"])
    return arms


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    prepare(args.src, args.out)
    if args.server:
        for seed in SEEDS:
            for scene in SCENES:
                h = cv.imread(str(args.out / f"{scene}-flow.png")).shape[0]
                execute(
                    args.server, graph(scene, h, seed, arms_for(scene, seed)), args.out
                )
