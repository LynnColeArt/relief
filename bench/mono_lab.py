"""Reproduce the S2 single-channel experiments."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np
from mono_geometry import circles, project, room
from mono_shape import compare, connected
from PIL import Image, ImageDraw, ImageFont
from s0 import fraction, gray, write_csv
from s0_fixtures import encode
from s2 import contacts, inputs, iou, matches


def render(kind, L, finish):
    """Fixed aperture excludes silhouette differences between a dome and a bowl."""
    y, x = np.mgrid[-64:65, -64:65] / 54
    z = np.sqrt(np.maximum(0, 1 - x * x - y * y))
    if kind == "flat":
        diffuse = L[2]
    else:
        sign = 1 if kind == "convex" else -1
        diffuse = np.maximum(0, L[2] * z + sign * (L[0] * x + L[1] * y))
    value = 0.13 + 0.55 * diffuse + 0 * x
    if finish == "brush":
        value *= 1 + 0.10 * np.cos(28 * x + 4 * y) * np.sin(19 * y)
    if finish == "shadow":
        value *= np.where(x + 0.25 * y > 0.13, 0.58, 1)
    return encode(np.where(x * x + y * y <= 1, value, 0.06))


def shape_lab(out):
    rows = []
    for k in range(12):
        az = -np.pi * (k + 0.5) / 12
        tilt = np.deg2rad([23, 38, 51, 64][k % 4])
        for side in ("above", "below"):
            t = tilt if side == "above" else -tilt
            L = np.array([np.cos(az) * np.sin(t), np.sin(az) * np.sin(t), np.cos(t)])
            for kind in ("flat", "convex", "concave"):
                for finish in ("clean", "brush", "shadow"):
                    im = render(kind, L, finish)
                    if kind == "convex":
                        np.testing.assert_array_equal(
                            im, render("concave", L * [-1, -1, 1], finish)
                        )
                    trials = compare(im, (64, 64, 54), L)
                    for policy, (vote, f, p, n) in trials.items():
                        rows.append(
                            {
                                "light": k,
                                "side": side,
                                "truth": kind,
                                "material": finish,
                                "policy": policy,
                                "choice": vote,
                                "flat": f,
                                "convex": p,
                                "concave": n,
                            }
                        )
    write_csv(out / "hypotheses.csv", rows)


def scene_lab(out):
    arc_rows = []
    room_rows = []
    details = {}
    for name, f, rgb, truth in inputs():
        im = np.asarray(Image.fromarray(rgb).convert("L"))
        path = out / name
        path.mkdir()
        Image.fromarray(im).save(path / "input.png")
        # Only the single 8-bit plane crosses into either detector.
        found = circles(im)
        fit = room(im)
        arcs = [(i, *c[1:]) for i, c in enumerate(found)]
        paired = matches(arcs, truth)
        info = []
        overlay = Image.fromarray(im).convert("RGB")
        draw = ImageDraw.Draw(overlay)
        for i, x, y, r in arcs:
            full = compare(im, (x, y, r))
            mask = connected(im, (x, y, r))
            hypotheses = (
                compare(im, (x, y, r), mask=mask)
                if mask.mean() > 0.35
                else {"blind": ["insufficient"], "above": ["insufficient"]}
            )
            info.append(
                {
                    "circle": [x, y, r],
                    "scores": hypotheses,
                    "full": full,
                    "used": float(mask.mean()),
                }
            )
            color = "#6ef5db" if hypotheses["blind"][0] == "unsigned" else "#ffbc5e"
            draw.ellipse((x - r, y - r, x + r, y + r), outline=color, width=2)
        arc_rows.append(
            {
                "case": name,
                "targets": len(truth),
                "matched": len(paired),
                "extra": len(arcs) - len(paired),
                "unsigned": sum(v["scores"]["blind"][0] == "unsigned" for v in info),
                "full_unsigned": sum(
                    info[i]["full"]["blind"][0] == "unsigned" for i, *_ in paired
                ),
                "matched_unsigned": sum(
                    info[i]["scores"]["blind"][0] == "unsigned" for i, *_ in paired
                ),
            }
        )
        for sign, filename in [(1, "outward"), (-1, "inward")]:
            height = np.full(im.shape, 0.5)
            yy, xx = np.indices(im.shape)
            for item in info:
                if item["scores"]["blind"][0] != "unsigned":
                    continue
                x, y, r = item["circle"]
                d = ((xx - x) ** 2 + (yy - y) ** 2) / r**2
                active = d < 0.70**2
                inside = connected(im, (x, y, r))
                height[active] = np.where(
                    inside, 0.5 + 0.5 * sign * np.sqrt(1 - d[active]), 0.5
                )
            gray(1 - height).save(path / (filename + ".png"))
        details[name] = info
        if fit is not None:
            panel, initial, independent, joint = fit
            for key, params in [
                ("initial", initial),
                ("independent", independent),
                ("joint", joint),
            ]:
                ids, d = project(im.shape, panel, params)
                gray(d).save(path / (key + ".png"))
                np.savez_compressed(path / (key + ".npz"), distance=d, ids=ids)
                x, y, a, b = params
                if key == "joint":
                    for u in (-a, a):
                        for v in (-b, b):
                            draw.line(
                                (x, y, x + 9 * u, y + 9 * v), fill="#6ef5db", width=2
                            )
                    draw.rectangle(
                        (x - a, y - b, x + a, y + b), outline="#6ef5db", width=2
                    )
                    draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#ffbc5e")
                if f.camera["projection"] == "pinhole":
                    room_rows.append(
                        {
                            "case": name,
                            "stage": key,
                            "vp_error": np.linalg.norm(
                                [x, y] - np.array(f.camera["center"])
                            ),
                            "precision": fraction(contacts(f.ids), contacts(ids)),
                            "recall": fraction(contacts(ids), contacts(f.ids)),
                            "post_iou": iou(ids == 5, f.ids == 5),
                            "ratio_mae": abs(d - f.z / 12).mean(),
                        }
                    )
                else:
                    room_rows.append({"case": name, "stage": "false_room_" + key})
        elif f.camera["projection"] == "pinhole":
            room_rows.append({"case": name, "stage": "abstained"})
        overlay.save(path / "proposals.png")
        print(name, len(paired), len(arcs), fit is not None, flush=True)
    write_csv(out / "arcs.csv", arc_rows)
    write_csv(out / "rooms.csv", room_rows)
    (out / "fits.json").write_text(json.dumps(details, indent=2))


def pairs_lab(out):
    from mono_shape import relative

    pairs = []
    for i in range(12):
        a = np.pi * (i + 0.5) / 6
        tilt = np.radians(20 + 5 * (i % 9))
        light = np.array(
            [np.cos(a) * np.sin(tilt), np.sin(a) * np.sin(tilt), np.cos(tilt)]
        )
        for mode, second in [
            ("shared", light),
            ("quarter", [-light[1], light[0], light[2]]),
            ("reversed", light * [-1, -1, 1]),
            ("frontal", [0, 0, 1]),
        ]:
            first = render("convex", light, "clean")
            for kind in ("convex", "concave"):
                other = render(kind, second, "clean")
                pairs.append(
                    {
                        "index": i,
                        "mode": mode,
                        "truth": "same" if kind == "convex" else "opposite",
                        "choice": relative(first, other),
                    }
                )
    write_csv(out / "relative.csv", pairs)


def hypotheses_sheet(out):
    board = Image.new("RGB", (1472, 908), "#101c28")
    pen = ImageDraw.Draw(board)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 30)
    font = ImageFont.truetype("DejaVuSans.ttf", 22)
    small = ImageFont.truetype("DejaVuSans.ttf", 19)
    pen.text((32, 23), "One image, two possible surfaces", font=title, fill="#87d8cc")
    pen.text(
        (32, 74),
        "Reversing the light across the image plane exactly cancels the change in curvature.",
        font=font,
    )
    light = np.array([-0.48, -0.6, 0.64])
    light /= np.linalg.norm(light)
    y, x = np.mgrid[-64:65, -64:65] / 54
    inside = x * x + y * y <= 1
    cap = np.sqrt(np.maximum(0, 1 - x * x - y * y))
    for j, (kind, L, label) in enumerate(
        [
            ("convex", light, "Dome · light above left"),
            ("concave", light * [-1, -1, 1], "Bowl · light below right"),
        ]
    ):
        off = 32 + j * 720
        pen.text((off, 138), label, font=font, fill="#87d8cc")
        raw = render(kind, L, "clean")
        height = np.where(inside, 0.5 + (0.5 if j == 0 else -0.5) * cap, 0.09)
        for k, (arr, name) in enumerate(
            [
                (raw, "Observed brightness"),
                (np.rint(255 * height).astype(np.uint8), "True height · white raised"),
            ]
        ):
            board.paste(Image.fromarray(arr).resize((328, 328)), (off + 344 * k, 187))
            pen.text((off + 344 * k, 525), name, font=small)
    pen.line((32, 586, 1432, 586), fill="#41566c")
    pen.text(
        (32, 615),
        "Clean controls   /   48 curved surfaces and 24 flat surfaces",
        font=title,
        fill="#87d8cc",
    )
    for j, (key, desc) in enumerate(
        [
            (
                "Unknown direction",
                "All 48 curved cases tied on sign. All 24 flat cases favored the plane.",
            ),
            (
                "Assume light from above",
                "24 correct signs with upper lighting. All 24 lower-lit signs reversed.",
            ),
            (
                "Supply light direction",
                "All 48 signs correct. The 24 flat cases still favored the plane.",
            ),
        ]
    ):
        pen.text((32, 692 + 56 * j), key, font=font, fill="#ffd38c")
        pen.text((370, 692 + 56 * j), desc, font=font)
    board.save(out / "hypotheses.png")


def gallery(out):
    board = Image.new("RGB", (1700, 1296), "#101c28")
    pen = ImageDraw.Draw(board)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 27)
    font = ImageFont.truetype("DejaVuSans.ttf", 21)
    for j, (folder, heading, keys, labels) in enumerate(
        [
            (
                "basket",
                "Basket   /   Two supported arcs, two signs with equal shading error",
                ["input", "proposals", "outward", "inward"],
                [
                    "Single-channel input",
                    "Supported circles",
                    "Dome hypothesis",
                    "Bowl hypothesis",
                ],
            ),
            (
                "bare_jpeg",
                "Bare corridor   /   JPEG quality 90",
                ["input", "proposals", "initial", "joint"],
                [
                    "Single-channel input",
                    "Estimated contacts",
                    "Rear rectangle",
                    "Joint fit",
                ],
            ),
            (
                "corridor_q60",
                "Textured corridor   /   JPEG quality 60",
                ["input", "proposals", "independent", "joint"],
                [
                    "Single-channel input",
                    "Estimated contacts",
                    "Independent lines",
                    "Joint fit",
                ],
            ),
        ]
    ):
        y = 20 + j * 426
        pen.text((24, y), heading, font=title, fill="#87d8cc")
        for i, (key, label) in enumerate(zip(keys, labels)):
            x = 24 + 416 * i
            with Image.open(out / folder / (key + ".png")) as im:
                board.paste(
                    im.resize((400, 300), Image.Resampling.LANCZOS), (x, y + 52)
                )
            pen.text((x, y + 364), label, font=font)
    board.save(out / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True)
    cv.setNumThreads(1)
    shape_lab(out)
    pairs_lab(out)
    hypotheses_sheet(out)
    scene_lab(out)
    gallery(out)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "revision": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "opencv": cv.__version__,
                "numpy": np.__version__,
            },
            indent=2,
        )
    )
