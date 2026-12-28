"""Recursive fixed-noise ComfyUI trials with one clean initial observation."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from fixed_diffusion import execute
from transport_lab import POSES, SEEDS, byte, geometry, remap
from transport_protect import graph, protect
from transport_score import load, project, visible

TRACK = [
    POSES["rest"],
    POSES["cover"],
    POSES["reveal"],
    (238, 239, 0.004, -49, 265, 12),
    (241, 231, -0.0045, 204, 132, 23),
    (213, 228, 0.0066, 301, 377, 38),
    (206, 250, 0.003, 171, 151, -25),
    POSES["reveal"],
]
ARMS = ("previous", "latest", "plain", "anchor")


def observe(images, t, arm, poses=TRACK, domains=None):
    owner, _, sheet, stone, *_ = geometry(poses[t])
    if domains is not None:
        owner = domains[t]
    init = np.full_like(images[0], 0.35)
    origin = np.full(owner.shape, -1, "i")
    # Read newest first. First observation wins in the persistent source layer.
    for i in reversed(range(t)):
        if arm == "previous" and i != t - 1:
            continue
        src = geometry(poses[i])[0] if domains is None else domains[i]
        uv = project(sheet, stone, owner, poses[i])
        keep = visible(src, owner, uv)
        if i == 0 and arm in ("plain", "anchor", "estimated", "trust", "enrolled"):
            # Retain broad changes from the latest generated frame.
            original = remap(images[0], uv)
            joint = keep & (origin >= 0)
            for label in (1, 2):
                mask = (joint & (owner == label)).astype("f")

                def smooth(a):
                    return cv.GaussianBlur(a, (0, 0), 8)

                delta = smooth((init - original) * mask[..., None]) / np.maximum(
                    0.01, smooth(mask)[..., None]
                )
                region = mask > 0
                original[region] += 0.35 * delta[region]
            init[keep] = original[keep]
        else:
            keep &= origin < 0
            init[keep] = remap(images[i], uv)[keep]
        origin[keep] = i
    for label in (1, 2):
        valid = (owner == label) & (origin >= 0)
        if valid.any():
            init[(owner == label) & (origin < 0)] = init[valid].mean(0)
    init = np.clip(init, 0, 1)
    mask = protect(init, owner, origin >= 0)
    if arm == "plain":
        mask[:] = 0
    if arm == "trust":
        # A generated fill never earns the authority of an observed mark.
        # Suppress freezing at source silhouettes and cropped rigid poses.
        source_uv = project(sheet, stone, owner, poses[0])
        src_owner = domains[0]
        confidence = np.zeros_like(mask)
        for label in (1, 2):
            distance = cv.distanceTransform(
                (src_owner == label).astype("uint8"), cv.DIST_L2, 5
            )
            interior = remap(distance, source_uv)
            region = (origin == 0) & (owner == label)
            confidence[region] = np.clip((interior[region] - 2) / 6, 0, 1)
        fraction = (owner == 2).sum() / max((src_owner == 2).sum(), 1)
        confidence[owner == 2] *= min(1.0, fraction / 0.85)
        mask *= confidence
    return init, mask, origin


def batch(seed, t, arms):
    merged = {}
    for arm in arms:
        g = graph(seed)
        del g["93"], g["94"]
        prefix = f"{seed}-{t}-{arm}"
        g["105"]["inputs"]["image"] = prefix + "-input.png"
        g["201"]["inputs"]["image"] = prefix + "-noise.png"
        g["100"]["inputs"]["image"] = f"depth-{t}.png"
        g["104"]["inputs"]["filename_prefix"] = "persistence/" + prefix

        def key(k, arm=arm):
            return k if int(k) < 100 else arm + "-" + k

        for k, node in g.items():
            for v in node["inputs"].values():
                if isinstance(v, list):
                    v[0] = key(v[0])
            merged[key(k)] = node
    return merged


def run(folder, source, server, arms, poses=TRACK, domains=None):
    folder.mkdir(parents=True, exist_ok=True)
    if source:
        (folder / "initial.png").write_bytes(source.read_bytes())
    enrolled = arms == ("enrolled",)
    start = 2 if enrolled else 0
    for t, pose in enumerate(poses if domains is None and not enrolled else []):
        cv.imwrite(str(folder / f"depth-{t}.png"), byte(geometry(pose)[1]))
    for seed in SEEDS:
        first = load(folder, f"{seed}-2-latest" if enrolled else "initial")
        histories = {a: [first] for a in arms}
        for t in range(start + 1, len(poses)):
            todo = []
            for arm, images in histories.items():
                name = f"{seed}-{t}-{arm}"
                frame = folder / (name + ".png")
                if frame.exists():
                    continue
                rgb, mask, origin = observe(
                    images, t - start, arm, poses[start:], domains
                )
                origin[origin >= 0] += start
                for key, value in [
                    ("input", byte(rgb)),
                    ("noise", byte(1 - mask)),
                    ("origin", (origin + 1).astype("uint8")),
                ]:
                    if not cv.imwrite(str(folder / f"{name}-{key}.png"), value):
                        raise OSError(key)
                todo.append(arm)
            if todo:
                job = batch(seed, t, todo)
                (folder / f"{seed}-{t}-{'_'.join(todo)}.json").write_text(
                    json.dumps(job, indent=2)
                )
                execute(server, job, folder)
            for arm, images in histories.items():
                images.append(load(folder, f"{seed}-{t}-{arm}"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--server", required=True)
    p.add_argument("--enrolled", action="store_true")
    args = p.parse_args()
    run(args.folder, args.source, args.server, ("enrolled",) if args.enrolled else ARMS)
