"""Render the independent lighting and curvature controls."""

import argparse
import csv
from pathlib import Path

import numpy as np
from light_lab import direction, face_values, post_image
from mono_lab import render
from PIL import Image, ImageDraw, ImageFont


def sheet(out):
    board = Image.new("RGB", (1590, 1220), "#101b28")
    draw = ImageDraw.Draw(board)
    blue = "#99cdec"
    mint = "#79e2c7"
    amber = "#ffca7a"

    def label(x, y, text, size=22, color="#ecf3f8", bold=False):
        font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
        )
        draw.text((x, y), text, font=font, fill=color)

    def patch(x, y, data, size):
        board.paste(
            Image.fromarray(np.uint8(data)).resize(
                (size, size), Image.Resampling.LANCZOS
            ),
            (x, y),
        )

    label(38, 26, "Which way does the light point?", 38, bold=True)
    label(
        38,
        91,
        "The observed gray patches are identical. A separate post and five calibrated faces reveal the lighting change.",
        25,
        blue,
    )
    for x, name in [
        (38, "Surface"),
        (306, "Observed gray"),
        (590, "Post shadow"),
        (868, "Reference faces"),
        (1220, "True relief"),
    ]:
        label(x, 158, name, 23, mint, True)
    rng = np.random.default_rng(42)
    y, x = np.mgrid[-64:65, -64:65] / 54
    cap = np.sqrt(np.maximum(0, 1 - x * x - y * y))
    for j, kind in enumerate(["convex", "concave"]):
        top = 206 + 240 * j
        sign = 1 - 2 * j
        L = direction(225, 48) * [sign, sign, 1]
        label(38, top + 52, kind.title(), 29, bold=True)
        label(38, top + 102, ["Light above left", "Light below right"][j], 21, amber)
        patch(306, top, render(kind, L, "clean"), 210)
        patch(590, top, 255 * post_image(L, rng), 210)
        values = face_values(L, rng)
        for b, (u, v) in zip(values, [(2, 1), (0, 1), (1, 2), (1, 0), (1, 1)]):
            a = 870 + u * 70
            c = top + v * 70
            draw.rectangle((a, c, a + 65, c + 65), fill=(int(255 * b),) * 3)
        patch(1220, top, 127 + 126 * sign * cap, 210)
    draw.line((38, 695, 1550, 695), fill="#43586f")
    label(38, 722, "Half the scene changes light direction by 180°", 30, bold=True)
    label(
        38,
        780,
        "Mean outcomes for the 23 surfaces beyond the anchor. Each block represents one surface.",
        22,
        blue,
    )
    with (out / "graph_summary.csv").open() as stream:
        rows = {
            (r["mode"], r["method"]): r
            for r in csv.DictReader(stream)
            if r["case"] == "reverse_half"
        }
    for i, (mode, method, name) in enumerate(
        [
            ("clean", "base", "Original graph"),
            ("clean", "direct", "Clean references"),
            ("bad_post", "direct", "Post can be wrong"),
            ("both_wrong", "direct", "Both can be wrong"),
            ("sparse", "field", "Half measured + field"),
        ]
    ):
        top = 845 + i * 60
        label(38, top, name, 22)
        row = rows[mode, method]
        a = 318.0
        for key, color in zip(
            ["correct", "wrong", "unresolved"], [mint, "#ff8278", "#63758b"]
        ):
            n = float(row[key])
            if n > 0:
                draw.rectangle((a, top, a + n * 40, top + 30), fill=color)
            a += 40 * n
        for k in range(1, 23):
            draw.line(
                (318 + k * 40, top, 318 + k * 40, top + 30), fill="#101b28", width=2
            )
        label(1260, top, f"{float(row['correct']):.1f} correct", 21)
    for x, name, color in [
        (318, "Correct", mint),
        (578, "Wrong", "#ff8278"),
        (840, "Unresolved", "#99adc5"),
    ]:
        label(x, 1155, name, 21, color, True)
    board.save(out / "lighting.png")


def grid_sheet(out):
    from illumination import extend
    from light_lab import GRID, X, Y, instruments

    board = Image.new("RGB", (1540, 945), "#101b28")
    pen = ImageDraw.Draw(board)

    def label(x, y, txt, size=21, color="#eaf1f7"):
        pen.text(
            (x, y), txt, font=ImageFont.truetype("DejaVuSans.ttf", size), fill=color
        )

    label(32, 24, "Estimating local light from partial observations", 35)
    label(
        32,
        84,
        "Arrows point toward the light. Only the 12 measured directions enter the interpolation.",
        23,
    )
    for j, head in enumerate(
        ["Actual lighting", "Shadow and plane observations", "Estimated light field"]
    ):
        label(38 + 502 * j, 146, head, 23, "#99cdec")
    for k, flip in enumerate([X >= 3, (X == 3) & (Y == 2)]):
        angles = np.where(flip, 145.0, -35.0)
        truth = np.column_stack(
            [np.cos(np.radians(angles)), np.sin(np.radians(angles))]
        )
        samples = instruments(angles, 42, np.random.default_rng(120), "sparse", 0)[2]
        estimate = extend(samples, GRID)
        top = 223 + 343 * k
        for j, field in enumerate((truth, samples, estimate)):
            for i, v in enumerate(field):
                pt = np.array([69 + 502 * j + X[i] * 74, top + Y[i] * 69])
                x, y = pt
                color = "#ff8074" if truth[i] @ v < 0 else "#76d9c3"
                pen.ellipse((x - 28, y - 28, x + 28, y + 28), fill="#1b3042")
                if not v.any():
                    label(x - 7, y - 15, "?" if j == 2 else "·", 24, "#a5bace")
                    continue
                a, b = pt - 16 * v, pt + 16 * v
                n = np.array([-v[1], v[0]])
                pen.line([tuple(a), tuple(b)], fill=color, width=4)
                pen.polygon(
                    [
                        tuple(b + 4 * v),
                        tuple(b - 9 * v + 7 * n),
                        tuple(b - 9 * v - 7 * n),
                    ],
                    fill=color,
                )
        label(
            34,
            top + 252,
            [
                "A broad reversal leaves four uncertain sites along the boundary.",
                "An isolated reversal between observations disappears. The red arrow points the wrong way.",
            ][k],
            22,
        )
    board.save(out / "sparse.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    sheet(out)
    grid_sheet(out)
