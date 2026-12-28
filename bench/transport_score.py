"""Compare last observation, cached surface coordinates and estimated RGB motion."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from identity_score import corr, hp, write
from PIL import Image, ImageDraw, ImageFont
from transport_lab import POSES, SEEDS, X, Y, byte, geometry, remap

XY = np.dstack([X, Y])


def project(sheet, stone, owner, pose):
    """Where was each target material sample in this earlier view?"""
    cx, cy, k, sx, sy, angle = POSES[pose] if isinstance(pose, str) else pose
    u, v = (sheet - [86, 302]).transpose(2, 0, 1) * 2
    uv = np.dstack([cx + (np.sin(k * u) / k if k else u), cy + v])
    c, t = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    u, v = (stone - [337, 449]).transpose(2, 0, 1) * 1.45
    rock = np.dstack([sx + c * u - t * v, sy + t * u + c * v])
    return np.where((owner == 2)[..., None], rock, uv).astype("f")


def valid_uv(uv):
    x, y = uv.transpose(2, 0, 1)
    return (x >= 0) & (x <= 447) & (y >= 0) & (y <= 511)


def visible(src, owner, uv):
    # All contributing bilinear taps must sample the same surface.
    ok = np.zeros_like(owner, bool)
    for label in (1, 2):
        ok |= (owner == label) & (remap((src == label).astype("f"), uv) == 1)
    return ok & valid_uv(uv)


def gather(images, pose, history):
    owner, _, sheet, stone, *_ = geometry(pose)
    result = np.zeros_like(images[history[0]])
    filled = np.zeros_like(owner, bool)
    for prev in history:
        uv = project(sheet, stone, owner, prev)
        good = visible(geometry(prev)[0], owner, uv) & ~filled
        result[good] = remap(images[prev], uv)[good]
        filled |= good
    return result, filled


def inject(render, transported, valid, owner):
    """Replace detail only inside an observed surface. Normalize filters at holes."""
    output = render.copy()
    for label in (1, 2):
        region = valid & (owner == label)
        weight = region.astype("f")
        diff = (transported - render) * weight[..., None]
        denom = cv.GaussianBlur(weight, (0, 0), 3)
        low = cv.GaussianBlur(diff, (0, 0), 3) / np.maximum(0.001, denom[..., None])
        output[region] += (diff - low)[region]
    return np.clip(output, 0, 1)


def gray(a):
    return cv.cvtColor(a, cv.COLOR_BGR2GRAY)


def flow(source, target):
    # Estimate both directions from RGB alone, without pose or layer labels.
    a, b = byte(gray(source)), byte(gray(target))

    def estimate(a, b):
        solver = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        return XY + solver.calc(a, b, None)

    backward = estimate(b, a)
    error = np.linalg.norm(remap(estimate(a, b), backward) - XY, axis=2)
    return backward, valid_uv(backward) & (error < 2)


def masks(pose):
    owner, _, sheet, stone, *_ = geometry(pose)

    def box(uv, x, y, w, h):
        return (abs(uv[..., 0] - x) < w) & (abs(uv[..., 1] - y) < h)

    return {
        "face": (owner == 1) & box(sheet, 68, 252, 36, 30),
        "label": (owner == 2) & box(stone, 322, 448, 22, 19),
    }


def load(folder, key):
    a = cv.imread(str(folder / f"{key}.png"))
    if a is None:
        raise FileNotFoundError(key)
    return a.astype("f") / 255


def score(out):
    folder = out / "run"
    images = {p: load(folder, p + "-appearance") for p in POSES}
    results = []
    estimates = []
    history = ["rest"]
    for pose in list(POSES)[1:]:
        goal = images[pose]
        owner, _, sheet, stone, *_ = geometry(pose)
        previous = history[0]
        last, seen = gather(images, pose, [previous])
        memory, known = gather(images, pose, history)
        uv = project(sheet, stone, owner, previous)
        unseen = (owner > 0) & ~seen
        regions = masks(pose)
        regions["surface"] = owner > 0
        regions["new"] = unseen
        for seed in SEEDS:
            sampled = load(folder, f"{pose}-appearance-{seed}")
            src = images[previous]
            uv_est, checked = flow(src, sampled)
            error = np.linalg.norm(uv_est - uv, axis=2)
            for name, ok in [("raw", valid_uv(uv_est)), ("checked", checked)]:
                accepted = ok & seen
                estimates.append(
                    {
                        "pose": pose,
                        "seed": seed,
                        "mode": name,
                        "coverage": accepted.sum() / seen.sum(),
                        "within3": (error[accepted] <= 3).mean(),
                        "false_accept": ok[unseen].mean() if unseen.any() else "",
                    }
                )
            fixed = inject(sampled, src, owner > 0, owner)
            naive = inject(sampled, remap(src, uv), owner > 0, owner)
            tracked = inject(sampled, remap(src, uv_est), checked, owner)
            short = inject(sampled, last, seen, owner)
            cached = inject(sampled, memory, known, owner)
            assert np.array_equal(short[unseen], sampled[unseen])
            methods = {
                "blurred": load(folder, f"{pose}-base-{seed}"),
                "sampled": sampled,
                "fixed": fixed,
                "flow": tracked,
                "unchecked": naive,
                "last": short,
                "memory": cached,
            }
            ref = hp(gray(goal))
            for name, output in methods.items():
                if name not in ("sampled", "blurred"):
                    cv.imwrite(str(folder / f"{pose}-{name}-{seed}.png"), byte(output))
                detail = hp(gray(output))
                for area, region in regions.items():
                    n = int(region.sum())
                    if n < 100:
                        continue
                    results.append(
                        {
                            "pose": pose,
                            "seed": seed,
                            "method": name,
                            "area": area,
                            "n": n,
                            "correlation": corr(detail[region], ref[region]),
                            "change": np.mean(abs(output[region] - sampled[region])),
                            "previous_visible": seen[region].mean(),
                            "cache_visible": known[region].mean(),
                        }
                    )
        history.insert(0, pose)
    write(out / "transport.csv", results)
    write(out / "flow.csv", estimates)
    for seed in SEEDS:
        gallery(out, seed)


def gallery(out, seed):
    columns = [
        "appearance",
        f"appearance-{seed}",
        f"fixed-{seed}",
        f"flow-{seed}",
        f"last-{seed}",
        f"memory-{seed}",
    ]
    titles = [
        "Target",
        "Generated",
        "Fixed pixels",
        "RGB motion",
        "Last view",
        "Surface memory",
    ]
    page = Image.new("RGB", (6 * 204 + 8, 4 * 256 + 38), "#132537")
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    for j, (arm, title) in enumerate(zip(columns, titles, strict=True)):
        x = 8 + j * 204
        draw.text((x, 8), title, font=font)
        for i, pose in enumerate(list(POSES)[1:]):
            y = 60 + i * 256
            if not j:
                draw.text(
                    (x, y - 23),
                    f"{pose.title()}   /   {seed}",
                    font=font,
                    fill="#ffcc81",
                )
            with Image.open(out / "run" / f"{pose}-{arm}.png") as im:
                page.paste(im.resize((196, 224), Image.Resampling.LANCZOS), (x, y))
    page.save(out / f"transport-{seed}.jpg", quality=96)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    score(p.parse_args().out)
