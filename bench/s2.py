"""Score RGB-only geometry hypotheses against S0 and new synthetic views."""

import argparse
import io
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from s0 import export, fraction, nodes, write_csv
from s0_fixtures import FRUIT, basket, cases, corridor
from s2_detect import detect


def jpeg(rgb, quality):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, "JPEG", quality=quality)
    return np.asarray(Image.open(stream))


def inputs():
    for name, f in cases():
        truth = (
            FRUIT
            if f.camera["projection"] == "orthographic" and name != "print"
            else ()
        )
        yield name, f, f.rgb, truth
        if name != "print":
            yield name + "_jpeg", f, jpeg(f.rgb, 90), truth
    for name, f, truth in [("basket", basket(), FRUIT), ("corridor", corridor(), ())]:
        yield (
            name + "_gray",
            f,
            np.asarray(Image.fromarray(f.rgb).convert("L").convert("RGB")),
            truth,
        )
        yield name + "_swap", f, f.rgb[:, :, [2, 0, 1]], truth
        yield name + "_q60", f, jpeg(f.rgb, 60), truth
    # Deliberate collision of material colors. Change appearance only.
    f = basket()
    rgb = f.rgb.copy()
    rgb[f.ids == 4] = [200, 52, 46]
    rgb[f.ids == 3] = [200, 52, 46]
    yield "shared_color", f, rgb, FRUIT
    for k, fruit in enumerate(
        [
            ((251, 159, 43), (173, 197, 49), (315, 188, 57)),
            ((238, 150, 44), (183, 195, 52), (300, 198, 47)),
            ((255, 176, 49), (177, 193, 56), (322, 194, 50)),
        ]
    ):
        f = basket(fruit=fruit)
        yield f"fruit_{k}", f, f.rgb, fruit
    for k, (vp, focal, post) in enumerate(
        [((232, 182), 288, 355), ((273, 207), 365, 160), ((286, 180), 302, 143)]
    ):
        f = corridor(post, center=vp, focal=focal)
        yield f"room_{k}", f, f.rgb, ()


def contacts(ids):
    def change(a, b):
        # Omit edges touching the freestanding panel.
        return (a != b) & (a != 5) & (b != 5)

    return change(ids[1:], ids[:-1]), change(ids[:, 1:], ids[:, :-1])


def matches(arcs, truth):
    # Greedy one-to-one matches within 5 px on both center and radius.
    used = set()
    result = []
    for label, x, y, r in arcs:
        available = [
            (float(np.hypot(x - u, y - v)), abs(r - s), j)
            for j, (u, v, s) in enumerate(truth)
            if j not in used
        ]
        if available:
            center, radius, j = min(available)
            if max(center, radius) <= 5:
                result.append((label, j + 2, center, radius))
                used.add(j)
    return result


def overlay(rgb, arcs, room):
    im = Image.fromarray(rgb)
    pen = ImageDraw.Draw(im)
    for _, x, y, r in arcs:
        pen.ellipse((x - r, y - r, x + r, y + r), outline="#00ffff", width=2)
        pen.ellipse((x - 3, y - 3, x + 3, y + 3), fill="white")
    if room is not None:
        (x, y), (a, b, c, d), surfaces, _ = room
        for u in (a, b):
            for v in (c, d):
                pen.line(
                    (x, y, x + 10 * (u - x), y + 10 * (v - y)), fill="#00ffff", width=2
                )
        pen.rectangle((a, c, b, d), outline="#00ffff", width=2)
        pen.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#ffb600", outline="black")
        py, px = np.where(surfaces == 5)
        if len(px):
            pen.rectangle(
                (int(px.min()), int(py.min()), int(px.max()), int(py.max())),
                outline="white",
                width=2,
            )
    return im


def gallery(out):
    rows = [
        (
            "Fruit arcs   /   Fitted circles and local convex relief",
            [
                ("basket", "source", "Original"),
                ("basket", "fit", "Circle proposals"),
                ("basket", "convex", "Local caps"),
                ("basket", "convex-spectral", "Spectral"),
            ],
        ),
        (
            "Perturbations   /   Proposals can survive compression or describe a flat print",
            [
                ("fruit_0", "fit", "Rearranged"),
                ("basket_jpeg", "fit", "JPEG 90"),
                ("basket_gray", "fit", "Grayscale · declined"),
                ("print", "fit", "Flat print · false relief"),
            ],
        ),
        (
            "Corridor   /   Fitted contacts, rear face and vanishing point",
            [
                ("corridor", "source", "Original"),
                ("corridor", "fit", "Contact geometry"),
                ("corridor", "depth", "Relative depth"),
                ("corridor", "depth-spectral", "Spectral"),
            ],
        ),
        (
            "Off-center view   /   Same detector, no camera parameters",
            [
                ("room_1", "source", "Original"),
                ("room_1", "fit", "Contact geometry"),
                ("room_1", "depth", "Relative depth"),
                ("room_1", "depth-spectral", "Spectral"),
            ],
        ),
    ]
    board = Image.new("RGB", (1712, 1688), "#101c28")
    pen = ImageDraw.Draw(board)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
    font = ImageFont.truetype("DejaVuSans.ttf", 21)
    for i, (heading, cells) in enumerate(rows):
        y = 20 + i * 418
        pen.text((24, y), heading, font=title, fill="#87d8cc")
        for j, (case, key, label) in enumerate(cells):
            x = 24 + j * 420
            with Image.open(out / case / (key + ".png")) as im:
                board.paste(
                    im.resize((404, 303), Image.Resampling.LANCZOS), (x, y + 47)
                )
            pen.text((x, y + 360), label, font=font)
    board.save(out / "comparison.png")


def assess(out):
    m = nodes()
    out.mkdir(parents=True)
    rows = []
    details = {}
    for name, f, rgb, truth in inputs():
        path = out / name
        path.mkdir()
        # No case identifier or synthetic geometry crosses this boundary.
        labels, arcs, room, direct = detect(m, rgb)
        Image.fromarray(rgb).save(path / "source.png")
        overlay(rgb, arcs, room).save(path / "fit.png")
        matched = matches(arcs, truth)
        record = {
            "name": name,
            "targets": len(truth),
            "direct": len(matches(direct, truth)),
            "found": len(matched),
            "extra": len(arcs) - len(matched),
            "center_px": None,
            "radius_px": None,
            "fruit_iou": None,
            "room": room is not None,
            "vp_px": None,
            "planes": None,
            "contact_px": None,
            "ratio_mae": None,
            "post_iou": None,
            "contact_precision": None,
            "contact_recall": None,
        }
        info = {"arcs": arcs, "direct": direct, "target": truth}
        if matched:
            record["center_px"] = np.mean([c for _, _, c, _ in matched])
            record["radius_px"] = np.mean([r for _, _, _, r in matched])
            record["fruit_iou"] = np.mean(
                [iou(labels == i, f.ids == j) for i, j, _, _ in matched]
            )
        planes = {"labels": labels}
        if arcs:
            y, x = np.indices(labels.shape)
            height = np.zeros_like(x, dtype=float)
            for label, cx, cy, r in arcs:
                mask = labels == label
                height[mask] = np.sqrt(
                    np.maximum(0, r * r - (x[mask] - cx) ** 2 - (y[mask] - cy) ** 2)
                )
            planes["caps"] = height
            export(m, path / "convex", 1 - height / max(c[3] for c in arcs))
        if room is not None:
            vp, bounds, surfaces, ratio = room
            info["vp"] = vp.tolist()
            info["rear"] = bounds.tolist()
            planes.update(ratio=ratio, surfaces=surfaces)
            export(m, path / "depth", ratio)
            if f.camera["projection"] == "pinhole":
                center = f.camera["center"]
                u, v = np.array(center)
                w, h = np.array([2.4, 1.6]) * f.camera["focal"] / 12
                record.update(
                    contact_precision=fraction(contacts(f.ids), contacts(surfaces)),
                    contact_recall=fraction(contacts(surfaces), contacts(f.ids)),
                    vp_px=np.linalg.norm(vp - center),
                    planes=(surfaces == f.ids).mean(),
                    contact_px=abs(bounds - [u - w, u + w, v - h, v + h]).mean(),
                    ratio_mae=abs(ratio - f.z / 12).mean(),
                    post_iou=iou(surfaces == 5, f.ids == 5),
                )
        np.savez_compressed(path / "planes.npz", **planes)
        details[name] = info
        rows.append(record)
    gallery(out)
    write_csv(out / "scores.csv", rows)
    manifest = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "cases": details,
    }
    (out / "fits.json").write_text(json.dumps(manifest, indent=2))


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    assess(parser.parse_args().out)
