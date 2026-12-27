"""Recover a receiver crease from warping of cast shadows."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from cast_lab import project_mask, save
from multi_shadow import GRID, assign, bend, fixture, score


def warp_search(bank, visible, obs, shortlist=False):
    """Score all inverse row maps by precomputing source/target row overlaps."""
    h = len(obs)
    y = np.arange(h)
    hypotheses = [(0, 1)] + [
        (s, k) for s in range(24, 105, 2) for k in (1.3, 1.6, 1.9, 2.2, 2.5)
    ]
    rows = np.array(
        [
            np.rint(np.where(y < s, s + (y - s) / k, y)).astype(int)
            for s, k in hypotheses
        ]
    )
    predicted = bank.any(1).astype("f")

    def counts(target):
        by_row = predicted @ target.astype("f").T
        return by_row[:, rows, y].sum(2)

    hits = counts(obs)
    scores = hits / np.maximum(1, counts(visible) + obs.sum() - hits)
    if shortlist:
        return [scores[:, 0].argmax(), scores.max(1).argmax()]
    flat = scores[:, 0].max()
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    gain = scores[i, j] - flat
    if gain < 0.035:
        i, j = scores[:, 0].argmax(), 0
    return hypotheses[j], gain, bank[i][:, rows[j]] & visible


def ownership_gallery(out, panels):
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new("RGB", (1000, 94 + len(panels) * 160), "#112132")
    d = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    d.text(
        (16, 12),
        "Three casters   /   Pink marks shared pixels. White lines show true or inferred surface bends.",
        font=font,
        fill="white",
    )
    for j, label in enumerate(
        ["Input union", "Reference", "Coarse fit", "Refined fit"]
    ):
        d.text((16 + 245 * j, 48), label, font=font, fill="#f7c882")
    colors = np.array([[48, 146, 241], [244, 157, 35], [29, 175, 140]])
    for i, (seed, objects, items) in enumerate(panels):
        for j, (mask, seam) in enumerate(items):
            a = np.full((*mask.shape[1:], 3), [60, 77, 94], dtype="uint8")
            for n, m in enumerate(mask):
                a[m] = colors[n]
                a[objects[n]] = (colors[n] + 255) // 2
            a[mask.sum(0) > 1] = [255, 50, 150]
            if j == 0:
                a[mask.any(0)] = [7, 16, 24]
            x, y = 16 + 245 * j, 80 + 160 * i
            canvas.paste(Image.fromarray(a), (x, y))
            if seam:
                d.line((x, y + seam, x + 223, y + seam), fill="white")
            d.text(
                (x, y + 129),
                f"Seed {seed}" if j == 0 else (f"Row {seam}" if seam else "Flat"),
                font=font,
                fill="white",
            )
    canvas.save(out / "ownership.png")


def cutouts(out):
    panels = []
    trials = []
    for seed in range(48):
        objects, layers = fixture(seed)
        visible = ~objects.any(0)
        bank = np.array([[project_mask(o, a, b) for o in objects] for a, b in GRID])
        rng = np.random.default_rng(707 + seed)
        seam = int(rng.integers(40, 87))
        for case, stretch in [("flat", 1), ("bent", rng.uniform(1.45, 2.35))]:
            truth = bend(layers, seam, stretch) & visible
            obs = truth.any(0)
            picks = warp_search(bank, visible, obs, True)
            params = set()
            for i in picks:
                a, b = GRID[i]
                params.update(
                    (a + da, b + db)
                    for da in np.arange(-0.4, 0.41, 0.1)
                    for db in np.arange(-0.3, 0.31, 0.1)
                )
            refined = np.array(
                [
                    [project_mask(o, a, b) for o in objects]
                    for a, b in sorted(params)
                    if abs(b) > 0.05
                ]
            )
            items = [(truth, 0), (truth, seam if case == "bent" else 0)]
            for mode, templates in [
                ("unknown", bank),
                ("refined", np.concatenate([bank, refined])),
                ("reference", layers[None]),
            ]:
                (s, k), gain, p = warp_search(templates, visible, obs)
                pred = assign(objects, obs, p)["joint"]
                if mode != "reference":
                    items.append((pred, s))
                trials.append(
                    dict(
                        seed=seed,
                        case=case,
                        mode=mode,
                        seam=seam,
                        stretch=stretch,
                        estimated=s,
                        factor=k,
                        gain=gain,
                        **score(pred, truth),
                    )
                )
            if seed < 3:
                panels.append((seed, objects, items))
    ownership_gallery(out, panels)
    save(out / "cutouts.csv", trials)


HEIGHT, WIDTH = 144, 288
Y, X = np.indices((HEIGHT, WIDTH))
CENTERS = np.arange(52, WIDTH, 72)


def surface(seam, tilt, slope):
    return slope * np.maximum(0, seam + tilt * (X - WIDTH / 2) - Y)


def render(z, q, base, rng, case, layout=0):
    # Orthographic view. Back-trace a directional ray to the elevated bars.
    u = X + q * z
    d = np.min(abs(u[:, :, None] - base), axis=2)
    matte = cv.GaussianBlur((d < 2.5).astype("f"), (5, 5), 0.75)
    bg = 0.73 + 0.04 * np.cos(X / 8) + 0.025 * np.sin(Y / 13)
    if case == "clutter":
        marks = np.random.default_rng(layout)
        for _ in range(13):
            x, y = marks.integers([0, 0], [WIDTH, HEIGHT])
            bg[
                y : y + int(marks.integers(5, 33)), x : x + int(marks.integers(4, 22))
            ] *= 0.38
    gray = bg * (1 - 0.65 * matte) + rng.normal(0, 0.014, z.shape)
    return np.clip(np.rint(gray * 255), 0, 255).astype("uint8")


def trace(strip):
    # Reject rows in which the footprint has merged with a dark marking.
    mask = strip < 115
    width = mask.sum(1)
    good = (width >= 3) & (width <= 8)
    y = np.where(good)[0]
    if len(y) < 70:
        return None
    x = (mask[good] @ np.arange(strip.shape[1])) / width[good]
    s = np.arange(y[10] + 1, y[-11])
    features = np.maximum(0, s[:, None] - y)
    centered = features - features.mean(1, keepdims=True)
    coeff = centered @ (x - x.mean()) / (centered**2).sum(1)
    residual = x - x.mean() - coeff[:, None] * centered
    cost = np.minimum(abs(residual), 2).mean(1)
    i = cost.argmin()
    baseline = np.median(x - coeff[i] * features[i])
    gain = np.minimum(abs(x - np.median(x)), 2).mean() - cost[i]
    if gain < 0.28 or coeff[i] >= -0.025 or cost[i] > 0.75:
        return None
    return baseline, s[i], -coeff[i]


def discover(gray):
    # Reserve the fourth trace exclusively for extrapolation tests.
    traces = []
    for j in range(3):
        t = trace(gray[:, 72 * j : 72 * (j + 1)])
        if t:
            x, y, r = t
            traces.append((x + 72 * j, y, r))
    if len(traces) < 3:
        return None
    x, y, r = np.array(traces).T
    tilt, seam = np.polyfit(x - WIDTH / 2, y, 1)
    if np.max(abs(y - seam - tilt * (x - WIDTH / 2))) > 5 or np.ptp(r) > 0.09:
        return None
    # Observed dx/dy = q*slope / (1 + q*slope*tilt).
    a = np.median(r)
    return seam, tilt, a / (1 - a * tilt)


def bars(out):
    results = []
    panels = []
    for seed in range(64):
        rng = np.random.default_rng(370 + seed)
        seam = rng.uniform(52, 88)
        tilt = rng.uniform(-0.17, 0.17)
        q = rng.uniform(0.75, 1.25)
        slope = rng.uniform(0.15, 0.30)
        base = CENTERS + rng.uniform(-3, 3, 4)
        for case, s in [
            ("flat", 0),
            ("strong", slope),
            ("weak", 0.042),
            ("clutter", slope),
            ("painted", 0),
        ]:
            z = surface(seam, tilt, s)
            im = render(z, q, base, rng, case, seed)
            if case == "strong":
                painted = im.copy()
            if case == "painted":
                im = painted
            # Shift the light horizontally by a known amount. A height of
            # 48 above the flat plane gives a 12-pixel baseline displacement.
            second_rng = np.random.default_rng(5000 + seed)
            second = render(z, q - 0.25, base - 12, second_rng, case, seed)
            if case == "painted":
                second = np.clip(
                    im.astype(float) + second_rng.normal(0, 5, im.shape), 0, 255
                ).astype("uint8")
            fit = discover(im)
            repeat = discover(second)
            verified = (
                fit is not None
                and repeat is not None
                and abs(fit[0] - repeat[0]) < 6
                and abs(fit[1] - repeat[1]) < 0.08
                and abs(fit[2] / q - repeat[2] / (q - 0.25)) < 0.04
            )
            # A second check tests actual track displacement against the baseline.
            if verified:

                def feet(a):
                    return np.array(
                        [
                            np.where(a[-22:, 72 * j : 72 * (j + 1)] < 115)[1].mean()
                            for j in range(3)
                        ]
                    )

                verified = abs(np.median(feet(im) - feet(second)) - 12) < 2

            h, t, k = fit or (0, 0, 0)
            estimate = surface(h, t, k / q)
            error = abs(estimate - z)
            results.append(
                {
                    "seed": seed,
                    "case": case,
                    "verified": int(verified),
                    "detected": int(fit is not None),
                    "seam": seam,
                    "tilt": tilt,
                    "slope": s,
                    "light": q,
                    "estimated": h,
                    "angle_error": abs(np.degrees(np.arctan(t) - np.arctan(tilt))),
                    "slope_est": k / q,
                    "mae": error.mean(),
                    "flat_mae": z.mean(),
                    "held_mae": error[:, 216:].mean(),
                    "uncal_mae": abs(q * estimate - z).mean(),
                }
            )
            if seed == 0 and case in ("strong", "weak", "clutter", "painted"):
                panels.append((case, im, z, estimate, error, h, t))
    save(out / "bars.csv", results)
    gallery(out, panels)


def gallery(out, panels):
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new("RGB", (1232, 830), "#112132")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    for i, name in enumerate(
        ["Observed traces", "True height", "Recovered height", "Absolute error"]
    ):
        draw.text((18 + 303 * i, 14), name, font=font, fill="white")
    for j, (name, im, z, estimate, error, h, t) in enumerate(panels):
        y = 76 + 187 * j
        draw.text((18, y - 26), name.capitalize(), font=font, fill="#f7c882")
        canvas.paste(Image.fromarray(im), (18, y))
        for i, a in enumerate([z, estimate, error], 1):
            rgb = cv.applyColorMap(
                np.clip(a * 8, 0, 255).astype("uint8"), cv.COLORMAP_VIRIDIS
            )
            canvas.paste(Image.fromarray(rgb[:, :, ::-1]), (18 + i * 303, y))
        if h:
            draw.line(
                (18, y + h - 144 * t, 305, y + h + 143 * t), fill="#ff5151", width=2
            )
        draw.line((234, y, 234, y + 143), fill="#f7c882")
    draw.text(
        (18, 800),
        "Red shows the inferred seam. The fourth trace is held out. All maps share a 0–32 height scale in pixel units.",
        font=font,
        fill="white",
    )
    canvas.save(out / "receiver.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    bars(args.output)
    cutouts(args.output)
