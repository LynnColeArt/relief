"""Projected silhouette experiments. Inputs are linear grayscale and binary masks."""

import csv
import io
from zipfile import ZipFile

import cv2
import numpy as np


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def project_mask(mask, shear, scale):
    # Vertical cardboard cutout hinged at its foot. Positive shear casts right.
    h, w = mask.shape
    foot = np.where(mask)[0].max()
    return cv2.warpAffine(
        mask.astype(np.uint8),
        np.float32([[1, -shear, shear * foot], [0, scale, (1 - scale) * foot]]),
        (w, h),
        flags=cv2.INTER_NEAREST,
    ).astype(bool)


def dark(gray, visible):
    # Common receiver support for every candidate, including wrong ones.
    ref = np.nanpercentile(np.where(visible, gray, np.nan), 80, axis=1)
    return (gray < 0.38 * ref[:, None]) & visible


def overlap(a, b):
    inter = np.count_nonzero(a & b)
    return inter / max(1, np.count_nonzero(a | b))


def photos(path, out):
    names = [
        "ball",
        "bear",
        "buddha",
        "cat",
        "cow",
        "goblet",
        "harvest",
        "pot1",
        "pot2",
        "reading",
    ]
    with ZipFile(path) as z:
        _evaluate_archive(z, names, out)


def _evaluate_archive(z, names, out):

    def read(name, file):
        return z.read(f"DiLiGenT/pmsData/{name}PNG/{file}")

    def image(name, file):
        a = cv2.imdecode(
            np.frombuffer(read(name, file), np.uint8), cv2.IMREAD_UNCHANGED
        )
        if a.ndim == 3:
            a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        return cv2.resize(a, (153, 128), interpolation=cv2.INTER_AREA)

    masks = np.array([image(n, "mask.png") > 127 for n in names])
    visible = cv2.dilate(masks.any(0).astype("uint8"), np.ones((5, 5), np.uint8)) == 0
    visible[96:] = False
    # A single shared footprint prevents identifying the target by its missing pixels.
    grid = [
        (x, y)
        for x in np.arange(-1.5, 1.51, 0.25)
        for y in (0.35, 0.55, 0.75, 1.0, 1.25, 1.5, 1.75)
    ]
    bank = np.array([[project_mask(m, x, y) & visible for m in masks] for x, y in grid])
    areas = bank.sum((2, 3))
    flat = bank.reshape(-1, visible.size).astype("f")
    rows = []
    examples = []
    lights = np.stack(
        [np.loadtxt(io.BytesIO(read(n, "light_directions.txt"))) for n in names], axis=1
    )
    for frame, L in enumerate(lights, 1):
        ims = [image(n, f"{frame:03}.png") for n in names]
        obs = np.array([dark(im[:96], visible[:96]) for im in ims])
        obs = np.pad(obs, ((0, 0), (0, 32), (0, 0)))
        counts = obs.sum((1, 2))
        inter = (flat @ obs.reshape(len(names), -1).astype("f").T).reshape(
            len(grid), len(names), -1
        )
        ious = inter / np.maximum(1, areas[:, :, None] + counts - inter)
        paired = ious.diagonal(axis1=1, axis2=2)
        for k, name in enumerate(names):
            # Other nine labeled objects at the same light calibrate a projection.
            g = np.delete(paired, k, axis=1).sum(axis=1).argmax()
            scores = ious[g, :, k]
            winner = scores.argmax()
            gap = np.sort(scores)[-1] - np.sort(scores)[-2]
            area_err = abs(areas[g] - counts[k])
            free = ious[:, :, k].max(axis=0)

            def credit(values, k=k):
                tied = values == values.max()
                return int(tied[k]) / tied.sum()

            pool = np.arange(len(names)) % 2 == k % 2
            fixed = paired[:, ~pool].sum(axis=1).argmax()
            held = ious[fixed, :, k].copy()
            held[~pool] = -1
            margin = np.diff(np.sort(held)[-2:])[0]
            absent = np.sort(np.delete(held, k))
            dx = 0 if not counts[k] else np.where(obs[k])[1].mean() - 76
            direction = abs(dx) > 8 and counts[k] >= 80 and abs(L[k, 0]) > 0.15
            rows.append(
                {
                    "absent_accept": int(
                        counts[k] >= 80
                        and absent[-1] >= 0.35
                        and absent[-1] - absent[-2] >= 0.08
                    ),
                    "mirror": credit(
                        np.where(
                            pool,
                            ious[grid.index((-grid[fixed][0], grid[fixed][1])), :, k],
                            -1,
                        )
                    ),
                    "object": name,
                    "frame": frame,
                    "held": credit(held),
                    "held_area": credit(
                        np.where(pool, -abs(areas[fixed] - counts[k]), -np.inf)
                    ),
                    "held_free": credit(np.where(pool, free, -1)),
                    "held_accept": int(
                        held.max() >= 0.35 and margin >= 0.08 and counts[k] >= 80
                    ),
                    "held_best": names[held.argmax()],
                    "held_iou": held.max(),
                    "held_margin": margin,
                    "pixels": counts[k],
                    "shear": grid[g][0],
                    "scale": grid[g][1],
                    "best": names[winner],
                    "iou": scores.max(),
                    "margin": gap,
                    "accepted": int(
                        scores.max() >= 0.35 and gap >= 0.08 and counts[k] >= 80
                    ),
                    "correct": credit(scores),
                    "area": credit(-area_err),
                    "free": credit(free),
                    "direction": int(direction),
                    "side_ok": int(direction and dx * L[k, 0] < 0),
                }
            )
            if name in ("pot2", "harvest", "buddha", "reading") and frame in (
                12,
                36,
                48,
                85,
                96,
            ):
                examples.append(
                    (
                        rows[-1],
                        ims[k],
                        obs[k],
                        bank[fixed, held.argmax()],
                        bank[fixed, k],
                    )
                )
    save(out / "photos.csv", rows)
    gallery(out, examples, visible)


def gallery(out, examples, visible):
    from PIL import Image, ImageDraw, ImageFont

    sheet = Image.new("RGB", (830, 55 + len(examples) * 138), "#112132")
    d = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 15)

    def label(x, y, s, color="white"):
        d.text((x, y), s, font=font, fill=color)

    for i, t in enumerate(
        ["Photograph", "Dark region", "Best projection", "Known caster", "Decision"]
    ):
        label(12 + i * 161, 17, t)
    for i, (r, im, obs, best, true) in enumerate(examples):
        y = 48 + 138 * i
        raw = np.minimum(255, 225 * (im / np.percentile(im, 99)) ** 0.5).astype("uint8")
        sheet.paste(Image.fromarray(raw), (12, y))
        for j, a in enumerate([obs, best, true], 1):
            rgb = np.where(visible[:, :, None], [83, 98, 113], [34, 47, 60])
            rgb[a] = [250, 191, 99]
            sheet.paste(Image.fromarray(rgb.astype("uint8")), (12 + j * 161, y))
        label(660, y + 12, f"{r['object']}  /  {r['frame']:03}")
        label(
            660,
            y + 40,
            r["held_best"] if r["held_accept"] else "Abstain",
            ("#67e1bc" if r["held"] == 1 else "#ff978b")
            if r["held_accept"]
            else "#b4bdc9",
        )
        label(660, y + 67, f"IoU  {r['held_iou']:.2f}")
        label(660, y + 90, f"Gap  {r['held_margin']:.2f}")
    sheet.save(out / "photos.png")


def synthetic(out):
    """Three upright cutouts. Segment dark components before consulting ownership."""
    rows = []
    for seed in range(48):
        rng = np.random.default_rng(seed)
        y, x = np.indices((96, 244))
        feet = []
        masks = []
        for i, u in enumerate([54, 122, 190]):
            v = int(rng.integers(69, 90))
            h = int(rng.integers(35, 64))
            w = int(rng.integers(6, 13))
            stem = (abs(x - u) < 4) & (y <= v) & (y > v - h)
            cap = ((x - u) / w) ** 2 + ((y - v + h - 9) / 10) ** 2 <= 1
            masks.append(stem | cap)
            feet.append((u, v))
        visible = ~np.any(masks, axis=0)
        slope = rng.choice([-1, 1]) * rng.uniform(0.78, 1.4)
        scale = rng.uniform(0.38, 0.8)
        truth = np.array([project_mask(m, slope, scale) & visible for m in masks])
        grid = [
            (a, b) for a in (-1.4, -1.1, -0.8, 0.8, 1.1, 1.4) for b in (0.4, 0.6, 0.8)
        ]
        bank = np.array(
            [[project_mask(m, a, b) & visible for m in masks] for a, b in grid]
        )
        noise = rng.normal(0, 0.015, x.shape)
        for case in ("clean", "fold", "paint", "missing", "split"):
            targets = truth.copy()
            if case == "fold":
                # Piecewise affine projection across a receiver seam.
                targets[:, :55] = targets[:, 55 - (55 - np.arange(55) + 1) // 2]
            if case == "missing":
                targets[1] = False
            if case == "split":
                targets[1] = project_mask(masks[1], -slope, scale) & visible
            im = np.where(targets.any(0), 0.14, 0.68) + noise
            if case == "paint":
                # Same image as clean. The middle projection is painted.
                targets[1] = False
            obs = dark(im, visible)
            g = np.argmax([overlap(a.any(0), obs) for a in bank])
            n, labels = cv2.connectedComponents(obs.astype("uint8"))
            found = set()
            for j in range(1, n):
                region = labels == j
                if region.sum() < 30:
                    continue
                support = np.array([(a & region).sum() / region.sum() for a in targets])
                owner = (
                    int(support.argmax())
                    if support.max() > 0.8 and np.sort(support)[-2] < 0.2
                    else -1
                )
                scores = np.array([overlap(region, a) for a in bank[g]])
                best = int(scores.argmax())
                near = int(
                    np.linalg.norm(
                        np.array(feet) - np.argwhere(region).mean(0)[::-1], axis=1
                    ).argmin()
                )
                accept = (
                    scores.max() >= 0.35
                    and np.sort(scores)[-1] - np.sort(scores)[-2] >= 0.08
                )
                if accept and best == owner:
                    found.add(owner)
                rows.append(
                    {
                        "seed": seed,
                        "case": case,
                        "component": j,
                        "owner": owner,
                        "nearest": near,
                        "best": best,
                        "accepted": int(accept),
                        "iou": scores.max(),
                        "recovered": "",
                        "available": "",
                    }
                )
            rows.append(
                {
                    "seed": seed,
                    "case": case,
                    "component": 0,
                    "owner": "",
                    "nearest": "",
                    "best": "",
                    "accepted": "",
                    "iou": "",
                    "recovered": len(found),
                    "available": int(targets.any((1, 2)).sum()),
                }
            )
    save(out / "synthetic.csv", rows)
