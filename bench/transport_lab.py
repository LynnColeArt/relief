"""Known material coordinates on a bending sheet and a moving foreground stone."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from identity_lab import SEEDS, byte, execute, workflow

# Sheet center, arc curvature, projected stone center and in-plane angle.
POSES = {
    "rest": (188, 226, 0, 339, 394, 0),
    "move": (244, 242, 0, 311, 367, 16),
    "bend": (244, 242, 0.0062, 311, 367, 16),
    "cover": (211, 253, 0.0062, 188, 166, -19),
    "reveal": (202, 238, -0.005, 119, 382, -32),
}
Y, X = np.indices((512, 448), dtype="f")


def remap(a, uv):
    return cv.remap(a, uv, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def geometry(pose):
    cx, cy, k, sx, sy, angle = POSES[pose] if isinstance(pose, str) else pose
    # Orthographic projection of a cylindrical strip parametrized by arc length.
    theta = np.arcsin(np.clip(k * (X - cx), -1, 1))
    s = theta / k if k else X - cx
    sheet = np.dstack([86 + s / 2, 302 + (Y - cy) / 2])
    cloth = (abs(s) <= 168) & (abs(Y - cy) <= 166)
    depth = np.full(X.shape, 0.08, "f")
    depth[cloth] = 0.48 + ((np.cos(theta[cloth]) - 1) / k / 640 if k else 0)
    # Front layer is strictly nearer than the most convex sheet.
    c, t = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    stone = np.dstack(
        [
            337 + (c * (X - sx) + t * (Y - sy)) / 1.45,
            449 + (-t * (X - sx) + c * (Y - sy)) / 1.45,
        ]
    ).astype("f")
    mask = np.zeros_like(X)
    cv.fillPoly(
        mask,
        [
            np.array(
                [
                    (267, 423),
                    (294, 402),
                    (344, 393),
                    (378, 371),
                    (406, 399),
                    (425, 497),
                    (386, 504),
                    (346, 495),
                    (304, 474),
                    (270, 456),
                ]
            )
        ],
        1,
    )
    front = remap(mask, stone) > 0.5
    depth[front] = 0.88 - 0.000003 * ((X[front] - sx) ** 2 + (Y[front] - sy) ** 2)
    owner = np.where(front, 2, cloth.astype("uint8"))
    return owner, depth, sheet, stone, theta, cloth


def textures(folder):
    def load(scene):
        a = cv.imread(str(folder / f"{scene}-source.png"))
        if a is None:
            raise FileNotFoundError(scene)
        return a.astype("f") / 255

    return load("Cloth3"), load("Rocks2")


def render(pose, materials):
    owner, depth, sheet, stone, theta, _ = geometry(pose)
    color = np.empty((*X.shape, 3), "f")
    color[:] = (0.30 + 0.13 * Y / 512)[..., None] * [0.96, 0.99, 1.03]
    for idx, (uv, texture) in enumerate(zip((sheet, stone), materials, strict=True), 1):
        light = 0.72 + 0.28 * np.cos(theta + 0.55) if idx == 1 else 0.95
        field = remap(texture, uv) * np.asarray(light)[..., None]
        color[owner == idx] = field[owner == idx]
    return byte(color), byte(depth)


def experiment(pose, seed, arms=("base", "appearance")):
    w = workflow("Cloth3", seed, arms)
    w["10"]["inputs"]["text"] = (
        "a photograph of a patterned fabric panel and a small pale stone in front of it, studio lighting"
    )
    for node in w.values():
        inputs = node["inputs"]
        for key in ["image", "filename_prefix"]:
            if isinstance(inputs.get(key), str):
                inputs[key] = (
                    inputs[key]
                    .replace("Cloth3-", pose + "-")
                    .replace("identity/", "transport/")
                )
    return w


def run(out, source, server):
    out.mkdir(exist_ok=True, parents=True)
    if source:
        for scene in ("Cloth3", "Rocks2"):
            name = f"{scene}-source.png"
            (out / name).write_bytes((source / name).read_bytes())
    materials = textures(out)
    for pose in POSES:
        color, depth = render(pose, materials)
        for name, image in [
            ("gated", depth),
            ("appearance", color),
            ("base", cv.GaussianBlur(color, (0, 0), 6)),
        ]:
            if not cv.imwrite(str(out / f"{pose}-{name}.png"), image):
                raise OSError(name)
        if pose == "rest":
            continue
        for seed in SEEDS:
            graph = experiment(pose, seed)
            (out / f"{pose}-{seed}.json").write_text(json.dumps(graph, indent=2))
            if server and not all(
                (out / f"{pose}-{a}-{seed}.png").exists()
                for a in ("appearance", "base")
            ):
                execute(server, graph, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    run(args.out, args.source, args.server)
