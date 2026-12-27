"""Multi-owner cast shadows. The fitter sees silhouettes and one binary observation."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from cast_lab import overlap, project_mask, save

GRID = [
    (a, b)
    for a in (-1.6, -0.8, -0.35, 0, 0.35, 0.8, 1.6)
    for b in (-1.2, -0.55, -0.2, 0.2, 0.55, 1, 1.6)
]


def bend(masks, seam, stretch):
    """Inverse raster map continuous at a horizontal plane contact."""
    y = np.arange(masks.shape[1])
    return masks[
        :, np.rint(np.where(y < seam, seam + (y - seam) / stretch, y)).astype(int)
    ]


def fit(objects, obs, seam=None):
    visible = ~objects.any(0)
    best = -1
    for a, b in GRID:
        base = np.array([project_mask(m, a, b) for m in objects])
        for stretch in [1, 1.6, 2.4] if seam is not None else [1]:
            p = (bend(base, seam, stretch) if stretch != 1 else base) & visible
            score = overlap(p.any(0), obs)
            if score > best:
                best, model, params = score, p, (a, b, stretch)
    return model, params


def distance(ms):
    return np.array(
        [cv.distanceTransform((~m).astype("uint8"), cv.DIST_L2, 3) for m in ms]
    )


def intervene(obs, removals, model):
    """Recover shared support by elimination and rank candidate blockers."""
    exclusive = obs & ~removals
    hidden = obs & ~exclusive.any(0)

    def two(cost):
        return exclusive | (hidden & (np.argsort(np.argsort(cost, axis=0), axis=0) < 2))

    return {
        "difference": exclusive,
        "all_possible": exclusive | hidden,
        "nearest_two": two(distance(exclusive)),
        "geometry_two": two(distance(model) + 0.22 * distance(exclusive)),
    }


def assign(objects, obs, model):
    """Keep all projected owners at intersections. Fall back to nearest support."""

    def single(cost):
        return (np.arange(len(objects))[:, None, None] == cost.argmin(0)) & obs

    near = distance(objects)
    costs = distance(model) + 0.22 * near
    one = single(costs)
    joint = (model & obs) | (one & ~model.any(0))
    return {"nearest": single(near), "single": one, "joint": joint}


def score(pred, truth):
    shared = truth.sum(0) > 1
    claimed = pred.sum(0) > 1
    # A tie or empty response is an unresolved link.
    votes = (
        truth.reshape(len(truth), -1).astype("f")
        @ pred.reshape(len(pred), -1).astype("f").T
    )
    win = votes == votes.max(1, keepdims=True)
    return {
        "links": int((win.diagonal() & (win.sum(1) == 1)).sum()),
        "casters": len(truth),
        "iou": float(np.mean([overlap(a, b) for a, b in zip(pred, truth)])),
        "shared": int(shared.sum()),
        "claimed": int(claimed.sum()),
        "exact": int((shared & (truth == pred).all(0)).sum()),
        "intersection": int((pred & truth).sum()),
        "predicted": int(pred.sum()),
        "reference": int(truth.sum()),
    }


def proposal(gray, objects):
    local = cv.morphologyEx(
        gray, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (35, 35))
    )
    return (gray < 0.65 * local) & ~objects.any(0)


def controlled(objects, truth):
    # Pick the two largest measured shadow layers. Translate complete pairs
    # to superpose their shadows while retaining distinct silhouettes.
    ids = np.argsort(truth.sum((1, 2)))[-2:]
    a, b = truth[ids]
    u, v = objects[ids]
    dy, dx = np.rint(np.argwhere(a).mean(0) - np.argwhere(b).mean(0)).astype(int)
    h, w = a.shape
    best = 0
    result = None
    for i in (-16, 0, 16):
        for j in (-16, 0, 16):

            def shift(m, tx=dx + i, ty=dy + j):
                return cv.warpAffine(
                    m.astype("uint8"), np.float32([[1, 0, tx], [0, 1, ty]]), (w, h)
                ).astype(bool)

            moved = shift(v)
            if moved.sum() < 0.8 * v.sum() or (moved & u).sum() > 0.1 * min(
                u.sum(), moved.sum()
            ):
                continue
            layers = np.array([a, shift(b)]) & ~(u | moved)
            common = layers.all(0).sum()
            if (
                common > best
                and common >= 20
                and min(layers.sum((1, 2))) - common >= 10
            ):
                best = common
                result = np.array([u, moved]), layers
    return result


def cases(z):
    from pycocotools.mask import decode

    data = json.loads(z.read("SOBA/annotations/SOBA_val_v2.json"))
    for im in data["images"]:
        anns = [r for r in data["annotations"] if r["image_id"] == im["id"]]
        if len(anns) < 4:
            continue
        gray = cv.imdecode(
            np.frombuffer(z.read("SOBA/SOBA/" + im["file_name"]), np.uint8), 0
        )
        size = tuple(round(n * 192 / max(gray.shape)) for n in gray.shape[::-1])
        fields = []
        for cat in [1, 2]:
            group = sorted(
                (r for r in anns if r["category_id"] == cat),
                key=lambda r: r["association"],
            )
            keys = [r["association"] for r in group]
            if cat == 1:
                order = keys
            elif order != keys:
                raise ValueError(im)
            raw = decode([r["segmentation"] for r in group])
            fields.append(
                np.array(
                    [
                        cv.resize(m, size, interpolation=cv.INTER_NEAREST) > 0
                        for m in raw.transpose(2, 0, 1)
                    ]
                )
            )
        objects, truth = fields
        keep = objects.any((1, 2)) & truth.any((1, 2))
        if keep.sum() >= 2:
            yield (
                im["id"],
                cv.resize(gray, size, interpolation=cv.INTER_AREA),
                objects[keep],
                truth[keep],
                int((raw.sum(2, dtype=np.int16) > 1).sum()),
            )


def pair_fit(objects, obs):
    """Rank every pair of warps by union IoU without a 4-D pixel buffer."""
    visible = ~objects.any(0)
    bank = np.array(
        [[project_mask(m, a, b) & visible for a, b in GRID] for m in objects]
    )

    def unions(masks):
        a, b = masks.reshape(2, len(GRID), -1).astype("f")
        return a.sum(1)[:, None] + b.sum(1)[None, :] - a @ b.T

    hits = unions(bank & obs)
    iou = hits / np.maximum(1, unions(bank) + obs.sum() - hits)
    i, j = np.unravel_index(iou.argmax(), iou.shape)
    return bank[[0, 1], [i, j]]


def photo_panel(out, panels):
    from PIL import Image, ImageDraw, ImageFont

    sheet = Image.new("RGB", (1000, 76 + 205 * len(panels)), "#101b29")
    d = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    for i, t in enumerate(
        [
            "SOBA validation",
            "Annotated owners",
            "From dark regions",
            "From supplied union",
        ]
    ):
        d.text((15 + i * 245, 12), t, font=font, fill="white")
    palette = np.array(
        [
            [35, 158, 248],
            [255, 168, 53],
            [62, 206, 152],
            [236, 92, 118],
            [177, 132, 255],
        ]
    )
    for j, (idx, gray, obj, truth, auto, known) in enumerate(panels):
        for k, p in enumerate([None, truth, auto, known]):
            a = np.repeat(gray[:, :, None], 3, 2)
            if k:
                a = (a * 0.35).astype("uint8")
                for n, m in enumerate(p):
                    a[m] = palette[n]
                    a[obj[n]] = (palette[n] + 255) // 2
                a[p.sum(0) > 1] = [255, 45, 162]
            sheet.paste(Image.fromarray(a), (15 + k * 245, 43 + 205 * j))
        d.text((214, 43 + j * 205), f"#{idx}", font=font, fill="white")
    d.text(
        (15, 46 + 205 * len(panels)),
        "SOBA v2 • Wang et al. • Pale silhouettes and saturated shadows share a hue. Pink indicates multiple claims.",
        font=font,
        fill="white",
    )
    sheet.save(out / "photos.png")


def experiment(path, out):
    rows = []
    panels = []
    examples = []
    with ZipFile(path) as z:
        for idx, gray, obj, truth, native in cases(z):
            for case, obs in [("photo", proposal(gray, obj)), ("union", truth.any(0))]:
                p, _ = fit(obj, obs)
                predictions = assign(obj, obs, p)
                if case == "photo":
                    auto = predictions["joint"]
                elif len(examples) < 6 and len(obj) <= 5:
                    examples.append((idx, gray, obj, truth, auto, predictions["joint"]))
                for mode, pred in predictions.items():
                    rows.append(
                        dict(
                            scene=idx,
                            case=case,
                            method=mode,
                            native=native,
                            **score(pred, truth),
                        )
                    )
            pair = controlled(obj, truth)
            if pair is None:
                continue
            masks, layers = pair
            obs = layers.any(0)
            model, _ = fit(masks, obs)
            predictions = assign(masks, obs, model)
            predictions["pair"] = assign(masks, obs, pair_fit(masks, obs))["joint"]
            # Counterfactual removals reveal exclusive pixels only under saturation.
            predictions["difference"] = obs & ~layers[::-1]
            for mode, pred in predictions.items():
                rows.append(
                    dict(
                        scene=idx,
                        case="composite",
                        method=mode,
                        native=0,
                        **score(pred, layers),
                    )
                )
            if len(panels) < 6:
                panels.append(
                    (idx, masks, layers, predictions["joint"], predictions["pair"])
                )
    save(out / "owners.csv", rows)
    gallery(out, panels)
    photo_panel(out, examples)


def gallery(out, panels):
    from PIL import Image, ImageDraw, ImageFont

    sheet = Image.new("RGB", (1000, 95 + len(panels) * 205), "#101b29")
    d = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    d.text(
        (20, 12),
        "SOBA mask composites     /     Blue and gold identify casters. Pink marks shared shadow.",
        font=font,
        fill="white",
    )
    for i, t in enumerate(
        [
            "Merged observation",
            "Reference layers",
            "Shared projection",
            "Separate projections",
        ]
    ):
        d.text((20 + i * 245, 55), t, font=font, fill="#d6e1ec")
    for j, (idx, masks, layers, one, joint) in enumerate(panels):
        for k, p in enumerate([None, layers, one, joint]):
            a = np.full((*masks.shape[1:], 3), [58, 74, 92], dtype=np.uint8)
            a[masks[0]] = [130, 201, 255]
            a[masks[1]] = [255, 221, 143]
            if p is None:
                a[layers.any(0)] = [9, 16, 25]
            else:
                a[p[0]] = [17, 107, 205]
                a[p[1]] = [209, 132, 22]
                a[p.all(0)] = [255, 69, 150]
            tile = Image.fromarray(a)
            tile.thumbnail((230, 180))
            sheet.paste(tile, (20 + k * 245, 90 + j * 205))
        d.text((20, 269 + j * 205), f"#{idx}", font=font, fill="white")
    sheet.save(out / "overlap.png")


def fixture(seed):
    rng = np.random.default_rng(seed)
    y, x = np.indices((128, 224))
    posts = []
    for u in (77, 110, 143):
        foot = int(rng.integers(112, 123) if u == 110 else rng.integers(81, 94))
        h = int(rng.integers(84, 104) if u == 110 else rng.integers(50, 69))
        stem = (abs(x - u) <= 4) & (y > foot - h) & (y <= foot)
        cap = ((x - u) / 15) ** 2 + ((y - foot + h - 12) / 13) ** 2 <= 1
        posts.append(stem | cap)
    posts = np.array(posts)
    shear = rng.choice([-1, 1]) * rng.uniform(0.58, 1.13)
    scale = rng.uniform(0.69, 1.09)
    layers = np.array([project_mask(p, shear, scale) for p in posts])
    return posts, layers


def height(node, gray):
    h, w = gray.shape
    linear = np.repeat(gray[:, :, None], 3, axis=2).astype("f")
    z, confidence = np.empty((2, h, w), "f")
    status = node._natural(
        w, h, linear, 1, 0, 0.65, 16, z, confidence, np.empty(3, "f")
    )
    if status != b"ok":
        raise RuntimeError(status)
    return z


def boundaries(node, seed, posts, truth):
    y, x = np.indices(posts.shape[1:])
    # Preserve the real albedo edge at x=112 as a negative control.
    surface = 0.55 + 0.04 * np.sin(x / 6) + 0.025 * np.cos(y / 5) - 0.18 * (x >= 112)
    if seed % 2:
        surface[:, 112:131] *= 0.58
    surface[posts.any(0)] = 0.82
    clean = height(node, surface)
    union = truth.any(0)
    obs = cv.GaussianBlur(union.astype("f"), (5, 5), 0.9)
    im = surface * (1 - 0.64 * obs)
    visible = ~posts.any(0)
    # Photometric ratio is known in this isolation test.
    detected = (im < 0.3) & visible
    model, _ = fit(posts, detected, 74)
    supported = detected & cv.dilate(
        model.any(0).astype("uint8"), np.ones((9, 9), "uint8")
    ).astype(bool)
    band = (
        cv.morphologyEx(
            union.astype("uint8"), cv.MORPH_GRADIENT, np.ones((5, 5), "uint8")
        ).astype(bool)
        & visible
    )
    for method, mask in [
        ("raw", np.zeros_like(union)),
        ("threshold", detected),
        ("projected", supported),
        ("known", union),
    ]:
        field = cv.GaussianBlur(mask.astype("f"), (5, 5), 0.9)
        result = height(node, np.clip(im / (1 - 0.64 * field), 0, 1))
        error = np.abs(result - clean)
        yield {
            "scene": seed,
            "case": "dark_strip" if seed % 2 else "receiver",
            "method": method,
            "mae": error[visible].mean(),
            "edge": error[band].mean(),
            "step": error[:, 109:115].mean(),
        }


def controls(out):
    from s0 import nodes

    node = nodes()
    rows = []
    edges = []
    captures = []
    for seed in range(48):
        posts, base = fixture(seed)
        for case, stretch in [("flat", 1), ("fold", 1.9)]:
            truth = bend(base, 74, stretch) & ~posts.any(0)
            obs = truth.any(0)
            for method, seam in [("flat", None), ("hinge", 74)]:
                p, params = fit(posts, obs, seam)
                pred = assign(posts, obs, p)["joint"]
                rows.append(
                    dict(
                        scene=seed,
                        case=case,
                        method=method,
                        bent=int(params[2] != 1),
                        **score(pred, truth),
                    )
                )
            if case == "fold":
                edges.extend(boundaries(node, seed, posts, truth))
                # Single-light saturation. Remaining shadow is the union of
                # all casters still present. Evaluate on fixed receiver pixels.
                removals = np.array(
                    [np.delete(truth, k, axis=0).any(0) for k in range(len(posts))]
                )
                rng = np.random.default_rng(4100 + seed)
                for pixels in (0, 1, 3):
                    shifted = np.array(
                        [
                            cv.warpAffine(
                                m.astype("uint8"),
                                np.float32([[1, 0, dx], [0, 1, dy]]),
                                (m.shape[1], m.shape[0]),
                            ).astype(bool)
                            for m, (dx, dy) in zip(
                                removals,
                                rng.integers(-pixels, pixels + 1, (len(posts), 2)),
                            )
                        ]
                    )
                    for name, pred in intervene(obs, shifted, p).items():
                        captures.append(
                            dict(
                                scene=seed,
                                case=f"shift_{pixels}",
                                method=name,
                                **score(pred, truth),
                            )
                        )
    save(out / "captures.csv", captures)
    save(out / "fold.csv", rows)
    save(out / "depth.csv", edges)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--soba", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    controls(args.output)
    if args.soba:
        experiment(args.soba, args.output)
